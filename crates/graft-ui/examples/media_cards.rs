//! media_cards: node-sized cards (and dock-sized panels) hosting `NodeMedia` / `MediaViewer` with the real
//! OutputRecords of a `graft run --json` (AM5), plus loader cards that preview their file before any run.
//! The canvas and the Outputs tab host the same entities; this example stands in for them where those
//! lanes have not wired the slot yet. Mode switches and picked files are written as the `SetInput` the
//! canvas would send, to the log panel, stderr and `--log FILE`.
//!
//! `cargo run -p graft-ui --example media_cards -- --events events.jsonl --card NODE[:TITLE[:out|cmp-image|cmp-video]] ...`
//!
//! - `--events FILE`: the JSON lines of `graft run --json` (the last `node_outputs` of a node wins).
//! - `--card NODE[:TITLE[:KIND]]`, repeatable: a card for the node's output records; `cmp-image` and
//!   `cmp-video` treat its ports `a` and `b` as a compare node.
//! - `--loader video|audio|text=PATH[=TITLE]`, repeatable: a loader widget card previewing PATH.
//!   `--range START,COUNT,EVERY` sets the frame range overlay of the video loaders.
//! - `--mode wipe|side|diff|onion`: starting compare mode. `--lod full|compact|silhouette`.
//! - `--dock`: dock-size panels instead of node cards. `--hide-all`: start with every slot hidden.
//! - `--log FILE`, `--size WxH`, `--data-dir PATH` (ignored). `GRAFT_AUDIO_OUT=null` for evidence runs.

use std::{io::Write, path::PathBuf};

use gpui_kit::*;
use graft_tokens as tk;
use graft_ui::canvas::viewport::Lod;
use graft_ui::media::{
    CompareMedia, CompareMode, FrameRange, MediaEvent, MediaHost, MediaKind, MediaSource,
};
use graft_ui::theme::{self, StyledExt};
use graft_ui::{actions, assets};

fn args() -> Vec<String> {
    std::env::args().skip(1).collect()
}

fn values(name: &str) -> Vec<String> {
    args()
        .windows(2)
        .filter(|w| w[0] == name)
        .map(|w| w[1].clone())
        .collect()
}

fn value(name: &str) -> Option<String> {
    values(name).into_iter().next()
}

fn flag(name: &str) -> bool {
    args().iter().any(|a| a == name)
}

fn usage(message: &str) -> ! {
    eprintln!("media_cards: {message}");
    std::process::exit(2)
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Out,
    CompareImage,
    CompareVideo,
}

/// One output file of a record, as the viewers want it.
fn record_source(record: &serde_json::Value) -> Option<(String, MediaSource)> {
    let port = record.get("port")?.as_str()?.to_owned();
    let path = record.get("path")?.as_str()?;
    let mime = record
        .get("mime")
        .and_then(|m| m.as_str())
        .unwrap_or("application/octet-stream");
    let mut meta = record
        .get("meta")
        .cloned()
        .filter(|m| m.is_object())
        .unwrap_or_else(|| serde_json::json!({}));
    for key in ["width", "height", "duration_ms"] {
        if let Some(v) = record.get(key).filter(|v| !v.is_null()) {
            meta[key] = v.clone();
        }
    }
    Some((port, MediaSource::new(path, mime, meta)))
}

/// The last `node_outputs` of each node in a `graft run --json` log: node -> (port, source) in record order.
fn load_outputs(path: &str) -> std::collections::HashMap<String, Vec<(String, MediaSource)>> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| usage(&format!("--events {path}: {e}")));
    let mut out = std::collections::HashMap::new();
    for line in text.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let run = v.get("run").unwrap_or(&v);
        if run.get("event").and_then(|e| e.as_str()) != Some("node_outputs") {
            continue;
        }
        let (Some(node), Some(records)) = (
            run.get("node").and_then(|n| n.as_str()),
            run.get("outputs").and_then(|o| o.as_array()),
        ) else {
            continue;
        };
        out.insert(
            node.to_owned(),
            records.iter().filter_map(record_source).collect(),
        );
    }
    out
}

struct Card {
    title: String,
    subtitle: String,
    node: String,
    media: Entity<MediaHost>,
    shown: bool,
    _events: Subscription,
}

struct Cards {
    cards: Vec<Card>,
    log: Vec<String>,
    log_file: Option<std::fs::File>,
    dock: bool,
}

fn lod() -> Lod {
    match value("--lod").as_deref() {
        None | Some("full") => Lod::Full,
        Some("compact") => Lod::Compact,
        Some("silhouette") => Lod::Silhouette,
        Some(other) => usage(&format!(
            "--lod {other:?}: expected full, compact or silhouette"
        )),
    }
}

fn mode() -> CompareMode {
    match value("--mode").as_deref() {
        None | Some("wipe") => CompareMode::Wipe,
        Some("side") => CompareMode::SideBySide,
        Some("diff") => CompareMode::Difference,
        Some("onion") => CompareMode::Onion,
        Some(other) => usage(&format!(
            "--mode {other:?}: expected wipe, side, diff or onion"
        )),
    }
}

fn range() -> Option<FrameRange> {
    let raw = value("--range")?;
    let n: Vec<u64> = raw.split(',').filter_map(|p| p.parse().ok()).collect();
    match n[..] {
        [start_frame, frame_count, every_nth] => Some(FrameRange {
            start_frame,
            frame_count,
            every_nth,
        }),
        _ => usage("--range expects START,COUNT,EVERY"),
    }
}

impl Cards {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let _ = window;
        let dock = flag("--dock");
        let outputs = value("--events")
            .map(|p| load_outputs(&p))
            .unwrap_or_default();
        let mut cards = Vec::new();
        for spec in values("--card") {
            let mut parts = spec.splitn(3, ':');
            let node = parts.next().unwrap_or("").to_owned();
            let title = parts
                .next()
                .filter(|t| !t.is_empty())
                .unwrap_or(&node)
                .to_owned();
            let shape = match parts.next() {
                None | Some("out") => Shape::Out,
                Some("cmp-image") => Shape::CompareImage,
                Some("cmp-video") => Shape::CompareVideo,
                Some(other) => usage(&format!("--card {spec}: kind {other:?} not understood")),
            };
            let records = outputs.get(&node).cloned().unwrap_or_else(|| {
                usage(&format!(
                    "--card {node}: no node_outputs record in --events"
                ))
            });
            let side = |port: &str| {
                records
                    .iter()
                    .filter(|(p, _)| p == port)
                    .map(|(_, s)| s.clone())
                    .collect::<Vec<_>>()
            };
            let media = cx.new(|_| {
                if dock {
                    MediaHost::dock()
                } else {
                    MediaHost::node()
                }
            });
            let start = mode();
            let (subtitle, files) = match shape {
                Shape::Out => (
                    "outputs".to_owned(),
                    records.iter().map(|(_, s)| s.clone()).collect::<Vec<_>>(),
                ),
                Shape::CompareImage => ("compare, images".to_owned(), Vec::new()),
                Shape::CompareVideo => ("compare, video".to_owned(), Vec::new()),
            };
            media.update(cx, |m, cx| match shape {
                Shape::Out => m.set_sources(files, cx),
                Shape::CompareImage => {
                    m.set_compare(side("a"), side("b"), CompareMedia::Image, start, cx)
                }
                Shape::CompareVideo => {
                    m.set_compare(side("a"), side("b"), CompareMedia::Video, start, cx)
                }
            });
            cards.push(Self::card(title, subtitle, node, media, cx));
        }
        for spec in values("--loader") {
            let mut parts = spec.splitn(3, '=');
            let (kind, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
            let title = parts.next().unwrap_or("Load file").to_owned();
            let (kind, input, exts) = match kind {
                "video" => (MediaKind::Video, "file", vec![]),
                "audio" => (MediaKind::Audio, "file", vec![]),
                "text" => (
                    MediaKind::Text,
                    "file",
                    vec![
                        "txt".to_owned(),
                        "md".to_owned(),
                        "json".to_owned(),
                        "csv".to_owned(),
                    ],
                ),
                other => usage(&format!(
                    "--loader {other:?}: expected video, audio or text"
                )),
            };
            let media = cx.new(|_| {
                if dock {
                    MediaHost::dock()
                } else {
                    MediaHost::node()
                }
            });
            let (file, range) = (
                (!path.is_empty()).then(|| PathBuf::from(path)),
                range().filter(|_| kind == MediaKind::Video),
            );
            media.update(cx, |m, cx| {
                m.set_input_file(file, kind, exts, cx);
                m.set_frame_range(range, cx);
            });
            cards.push(Self::card(
                title,
                format!("loader, {input} widget"),
                format!("loader_{}", cards.len()),
                media,
                cx,
            ));
        }
        if cards.is_empty() {
            usage("--card or --loader is required");
        }
        let level = lod();
        for card in &cards {
            card.media.update(cx, |m, cx| m.set_lod(level, cx));
            if flag("--hide-all") {
                card.media.update(cx, |m, cx| m.set_visible(false, cx));
            }
        }
        let log_file = value("--log").and_then(|p| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
        });
        Cards {
            cards,
            log: Vec::new(),
            log_file,
            dock,
        }
    }

    fn card(
        title: String,
        subtitle: String,
        node: String,
        media: Entity<MediaHost>,
        cx: &mut Context<Self>,
    ) -> Card {
        let name = node.clone();
        let events = cx.subscribe(&media, move |this, _, event: &MediaEvent, cx| {
            this.on_event(&name, event, cx)
        });
        Card {
            title,
            subtitle,
            node,
            media,
            shown: true,
            _events: events,
        }
    }

    /// What the canvas would do with a media event: a `SetInput` on the node, or a notice.
    fn on_event(&mut self, node: &str, event: &MediaEvent, cx: &mut Context<Self>) {
        let line = match event {
            MediaEvent::ModeChanged(mode) => format!(
                "SetInput {{ node: {node}, input: mode, value: \"{}\" }}",
                mode.input_value()
            ),
            MediaEvent::FileChosen(path) => format!(
                "SetInput {{ node: {node}, input: file, value: {{ path: {:?} }} }}",
                path.file_name().unwrap_or_default()
            ),
            MediaEvent::Error(why) => format!("Notice {{ node: {node}, error: {why:?} }}"),
            MediaEvent::RangeChanged { start, end } => format!(
                "Transaction {{ SetInput {{ node: {node}, input: start, value: {start:.3} }}, SetInput {{ node: {node}, input: end, value: {end:.3} }} }}"
            ),
            MediaEvent::ApplyStems(mix) => {
                format!("Apply stem mix {{ node: {node}, stems: {} }}", mix.len())
            }
        };
        eprintln!("media_cards: {line}");
        if let Some(file) = &mut self.log_file {
            let _ = writeln!(file, "{line}");
        }
        self.log.push(line);
        cx.notify();
    }

    fn render_card(&self, index: usize, cx: &mut Context<Self>) -> Div {
        let card = &self.cards[index];
        let band = div()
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
                    .child(card.title.clone()),
            )
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(card.subtitle.clone()),
            )
            .child(
                div()
                    .id(("toggle", index))
                    .px(theme::px_space(tk::Space::S))
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .cursor_pointer()
                    .child(if card.shown { "Hide" } else { "Show" })
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| this.toggle(index, cx)),
                    ),
            );
        let pad = if self.dock {
            tk::Space::M
        } else {
            tk::Space::S
        };
        let mut body = div().p(theme::px_space(pad));
        if card.shown {
            body = body.child(card.media.clone());
        }
        div()
            .flex_none()
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(band)
            .child(body)
    }

    fn toggle(&mut self, index: usize, cx: &mut Context<Self>) {
        let card = &mut self.cards[index];
        card.shown = !card.shown;
        let shown = card.shown;
        card.media.update(cx, |m, cx| m.set_visible(shown, cx));
        let line = format!("{} {}", card.node, if shown { "shown" } else { "hidden" });
        self.log.push(line);
        cx.notify();
    }
}

impl Render for Cards {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut row = div()
            .flex()
            .flex_wrap()
            .items_start()
            .gap(theme::px_space(tk::Space::L));
        for index in 0..self.cards.len() {
            row = row.child(self.render_card(index, cx));
        }
        let log = self.log.iter().rev().take(6).rev().fold(
            div()
                .flex()
                .flex_col()
                .p(theme::px_space(tk::Space::S))
                .bg(theme::color(tk::ColorRole::SurfaceSunken))
                .rounded(theme::px_radius(tk::Radius::Small)),
            |col, line| {
                col.child(
                    div()
                        .type_role(tk::TypeRole::Value)
                        .text_color(theme::color(tk::ColorRole::Foreground))
                        .child(line.clone()),
                )
            },
        );
        div()
            .id("cards")
            .size_full()
            .overflow_y_scroll()
            .bg(theme::color(tk::ColorRole::Canvas))
            .p(theme::px_space(tk::Space::L))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(row)
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child("Events the canvas would send"),
            )
            .child(log)
    }
}

fn main() {
    let size = value("--size").and_then(|s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse::<f32>().ok()?, h.parse::<f32>().ok()?))
    });
    gpui_kit::application()
        .with_assets(assets::AppAssets)
        .run(move |cx: &mut App| {
            if let Err(e) = assets::register_fonts(cx) {
                eprintln!("media_cards: fonts: {e}");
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
            gpui_kit::open_window(options, cx, |window, cx| {
                cx.new(|cx| Cards::new(window, cx))
            })
            .detach_and_log_err(cx);
        });
}
