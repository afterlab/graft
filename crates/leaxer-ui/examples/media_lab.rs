//! media_lab: the video player (AM1) at node-body size and at dock size, or several node-body players
//! to show the decoder budget. Writes one JSON line per second with frame-pacing and memory readings.
//!
//! `cargo run -p leaxer-ui --example media_lab -- --clip FILE [--poster PNG] [--budget N] [--autoplay]`
//!
//! - `--clip FILE`: the video to play (required).
//! - `--poster PNG`: a poster written by a producer (`meta.poster`); default: frame 0 of the clip.
//! - `--budget N`: N node-body players instead of the node + dock pair (budget evidence).
//! - `--autoplay`: every player starts playing once its clip is probed.
//! - `--no-loop`: players stop at the end instead of looping.
//! - `--log FILE`: append the per-second readings there (they also go to stderr).
//! - `--quit-after N`: quit after N readings.
//! - `--size WxH`: initial window size in logical px.
//!
//! A flag value that cannot be read stops with a usage error (exit code 2).

use std::{io::Write, path::PathBuf, time::Instant};

use gpui_kit::*;
use leaxer_tokens as tk;
use leaxer_ui::media::video::{self, PlayerLayout, VideoPlayer, VideoSource, budget};
use leaxer_ui::theme::{self, StyledExt};
use leaxer_ui::{actions, assets};

fn usage_error(message: &str) -> ! {
    eprintln!("media_lab: {message}");
    std::process::exit(2)
}

fn args() -> Vec<String> {
    std::env::args().skip(1).collect()
}

fn value(name: &str) -> Option<String> {
    let args = args();
    let at = args.iter().position(|a| a == name)?;
    Some(
        args.get(at + 1)
            .cloned()
            .unwrap_or_else(|| usage_error(&format!("{name} needs a value"))),
    )
}

fn parsed<T>(name: &str, expected: &str, parse: impl Fn(&str) -> Option<T>) -> Option<T> {
    let raw = value(name)?;
    Some(parse(&raw).unwrap_or_else(|| {
        usage_error(&format!(
            "{name} {raw:?} not understood: expected {expected}"
        ))
    }))
}

fn flag(name: &str) -> bool {
    args().iter().any(|a| a == name)
}

/// Resident set size of this process in bytes (Linux; `None` elsewhere).
fn rss_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages * 4096)
}

const MIB: f64 = (1u64 << 20) as f64;

struct Slot {
    name: String,
    player: Entity<VideoPlayer>,
    shown: bool,
}

struct Lab {
    slots: Vec<Slot>,
    budget_mode: bool,
    log: Option<std::fs::File>,
    started: Instant,
    readings: u32,
    quit_after: Option<u32>,
    summary: String,
    _sampler: Task<()>,
}

impl Lab {
    fn new(
        source: VideoSource,
        players: usize,
        budget_mode: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let (autoplay, looping) = (flag("--autoplay"), !flag("--no-loop"));
        let slots = (0..players)
            .map(|n| {
                let (name, layout) = match (budget_mode, n) {
                    (true, n) => (format!("node {}", n + 1), PlayerLayout::node_body()),
                    (false, 0) => ("node".to_owned(), PlayerLayout::node_body()),
                    (false, _) => ("dock".to_owned(), PlayerLayout::dock()),
                };
                let source = source.clone();
                let player = cx.new(|cx| {
                    let mut p = VideoPlayer::new(layout, cx);
                    p.set_looping(looping, cx);
                    p.set_source(source, cx);
                    if autoplay {
                        p.play(cx);
                    }
                    p
                });
                Slot {
                    name,
                    player,
                    shown: true,
                }
            })
            .collect();
        let log = value("--log").map(|path| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .unwrap_or_else(|e| usage_error(&format!("--log {path}: {e}")))
        });
        let sampler = cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(tk::timing::FRAME_LOG_INTERVAL)
                    .await;
                if this
                    .update_in(cx, |lab, window, cx| lab.sample(window, cx))
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            slots,
            budget_mode,
            log,
            started: Instant::now(),
            readings: 0,
            quit_after: parsed("--quit-after", "a count of readings", |s| s.parse().ok()),
            summary: String::new(),
            _sampler: sampler,
        }
    }

    /// One reading: every player's present intervals since the last reading, RSS and held images.
    fn sample(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (images, image_bytes) = video::live_images();
        let rss = rss_bytes().map_or(-1.0, |b| b as f64 / MIB);
        let players: Vec<serde_json::Value> = self
            .slots
            .iter()
            .map(|slot| {
                slot.player.update(cx, |p, _| {
                    let mut iv = p.take_intervals();
                    iv.sort_by(f64::total_cmp);
                    let ms = |q: f64| iv.get(((iv.len() as f64 - 1.0) * q).round() as usize).map_or(0.0, |v| v * 1e3);
                    let mean = if iv.is_empty() { 0.0 } else { iv.iter().sum::<f64>() / iv.len() as f64 * 1e3 };
                    serde_json::json!({
                        "name": slot.name, "state": format!("{:?}", p.state()), "visible": p.visible(),
                        "decoding": p.decoding(), "frame": p.shown_index(), "pos_s": (p.position() * 1e3).round() / 1e3,
                        "decode": p.shown_size().map(|(w, h)| format!("{w}x{h}")),
                        "presented": p.stats.presented, "dropped": p.stats.dropped, "loops": p.stats.loops,
                        "presents": iv.len(), "interval_ms": { "mean": round2(mean), "p50": round2(ms(0.5)), "p95": round2(ms(0.95)), "max": round2(ms(1.0)) },
                    })
                })
            })
            .collect();
        let size = window.viewport_size();
        let line = serde_json::json!({
            "t_s": round2(self.started.elapsed().as_secs_f64()), "rss_mib": round2(rss), "images": images,
            "image_mib": round2(image_bytes as f64 / MIB), "decoders": budget::running(), "max_decoders": budget::MAX_DECODERS,
            "window": format!("{}x{}", f32::from(size.width), f32::from(size.height)), "scale": window.scale_factor(), "players": players,
        });
        eprintln!("{line}");
        if let Some(log) = &mut self.log {
            let _ = writeln!(log, "{line}");
        }
        self.summary = format!(
            "RSS {rss:.1} MiB  \u{b7}  frames held {images} ({:.2} MiB)  \u{b7}  decoders {}/{}  \u{b7}  scale {}",
            image_bytes as f64 / MIB,
            budget::running(),
            budget::MAX_DECODERS,
            window.scale_factor()
        );
        self.readings += 1;
        if self.quit_after.is_some_and(|n| self.readings >= n) {
            cx.quit();
        }
        cx.notify();
    }

    fn toggle_shown(&mut self, index: usize, cx: &mut Context<Self>) {
        let Some(slot) = self.slots.get_mut(index) else {
            return;
        };
        slot.shown = !slot.shown;
        let shown = slot.shown;
        slot.player.update(cx, |p, cx| p.set_visible(shown, cx));
        cx.notify();
    }

    fn header_button(&self, index: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let shown = self.slots[index].shown;
        div()
            .id(("hide", index))
            .px(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::Field))
            .hover(|s| s.bg(theme::color(tk::ColorRole::BorderHover)))
            .cursor_pointer()
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(if shown { "Hide" } else { "Show" })
            .on_click(cx.listener(move |lab, _: &ClickEvent, _, cx| lab.toggle_shown(index, cx)))
    }

    /// A node card around the node-body player: title band, body padding, card border.
    fn node_card(&self, index: usize, cx: &mut Context<Self>) -> Div {
        let slot = &self.slots[index];
        let title = div()
            .h(theme::px_size(tk::Size::NodeTitleBand))
            .px(theme::px_space(tk::Space::S))
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(
                div()
                    .flex_1()
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child(format!("Preview Video ({})", slot.name)),
            )
            .child(self.header_button(index, cx));
        let mut body = div().p(theme::px_space(tk::Space::S));
        if slot.shown {
            body = body.child(slot.player.clone());
        }
        div()
            .flex_none()
            .w(theme::px_size(tk::Size::NodeCardWidth))
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(title)
            .child(body)
    }

    /// A dock-width panel around the dock-size player.
    fn dock_panel(&self, index: usize, cx: &mut Context<Self>) -> Div {
        let slot = &self.slots[index];
        let header = div()
            .h(theme::px_size(tk::Size::TitleBar))
            .px(theme::px_space(tk::Space::M))
            .flex()
            .items_center()
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(
                div()
                    .flex_1()
                    .type_role(tk::TypeRole::Title)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child("Outputs (dock)"),
            )
            .child(self.header_button(index, cx));
        let mut body = div().p(theme::px_space(tk::Space::M));
        if slot.shown {
            body = body.child(slot.player.clone());
        }
        div()
            .flex_none()
            .w(px(tk::dock::RIGHT_WIDTH))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(header)
            .child(body)
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

impl Render for Lab {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut row = div()
            .flex()
            .flex_wrap()
            .items_start()
            .gap(theme::px_space(tk::Space::L));
        for index in 0..self.slots.len() {
            row = row.child(if self.budget_mode || index == 0 {
                self.node_card(index, cx)
            } else {
                self.dock_panel(index, cx)
            });
        }
        div()
            .id("lab")
            .size_full()
            .overflow_y_scroll()
            .bg(theme::color(tk::ColorRole::Canvas))
            .p(theme::px_space(tk::Space::L))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(
                div()
                    .type_role(tk::TypeRole::Title)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child("media_lab: video player"),
            )
            .child(
                div()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(self.summary.clone()),
            )
            .child(row)
    }
}

fn main() {
    let clip = value("--clip")
        .map(PathBuf::from)
        .unwrap_or_else(|| usage_error("--clip FILE is required"));
    let source = VideoSource {
        path: clip,
        poster: value("--poster").map(PathBuf::from),
    };
    let budget_players: Option<usize> = parsed("--budget", "a player count from 1 to 16", |s| {
        s.parse().ok().filter(|n| (1..=16).contains(n))
    });
    let size = parsed("--size", "WxH in logical px, such as 2000x1200", |s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse::<f32>().ok()?, h.parse::<f32>().ok()?))
    });
    gpui_kit::application()
        .with_assets(assets::AppAssets)
        .run(move |cx: &mut App| {
            if let Err(e) = assets::register_fonts(cx) {
                eprintln!("media_lab: fonts: {e}");
            }
            gpui_kit::init(cx);
            theme::apply(cx);
            actions::install(cx);
            let (width, height) =
                size.unwrap_or((tk::window::DEFAULT_WIDTH, tk::window::DEFAULT_HEIGHT));
            let bounds = Bounds::centered(None, gpui_kit::size(px(width), px(height)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            };
            let players = budget_players.unwrap_or(2);
            gpui_kit::open_window(options, cx, move |window, cx| {
                cx.new(|cx| Lab::new(source, players, budget_players.is_some(), window, cx))
            })
            .detach_and_log_err(cx);
        });
}
