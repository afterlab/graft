//! media_lab: the video player (AM1) and the audio player (AM2) at node-body size and at dock size, or
//! several node-body players to show the decoder budget. Writes one JSON line per second with frame-pacing and memory readings.
//!
//! `cargo run -p graft-ui --example media_lab -- --clip FILE [--poster PNG] [--budget N] [--autoplay]`
//!
//! - `--clip FILE`: the video to play (a clip with audio plays its sound; the audio is the clock).
//! - `--audio FILE`: an audio file (wav, flac, mp3, ogg vorbis), repeatable: each gets a node card and a dock
//!   panel with a waveform. At least one of `--clip` and `--audio` is required.
//! - `--still FILE[@mask|@latent|@value]`, repeatable: a still viewer (image, mask, latent preview, text, JSON tree
//!   or value summary by extension; the suffix sets the role or the value-summary mime), in a node card and a
//!   dock panel. `--list A,B,C` (same syntax per item): one list viewer pair with a strip. `--lod full|compact|silhouette`
//!   sets the level of detail of the still viewers.
//! - `--compare A,B`: an image compare (AM4), a node card and a dock panel; a side may be several files joined
//!   with `+` (a batch, paired by index). `--compare-video A,B`: a video compare on one transport. `--mode
//!   wipe|side|diff|onion` sets the starting mode (video: wipe or side), `--wipe F` the divider (0..1).
//! - `--poster PNG`: a poster written by a producer (`meta.poster`); default: frame 0 of the clip.
//! - `--budget N`: N node-body players instead of the node + dock pair (budget evidence).
//! - `--autoplay`: every player starts playing once its clip is probed or decoded.
//!
//! `GRAFT_AUDIO_OUT=null` sends sound to the null sink (always use it for evidence runs).
//! - `--no-loop`: players stop at the end instead of looping.
//! - `--log FILE`: append the per-second readings there (they also go to stderr).
//! - `--quit-after N`: quit after N readings.
//! - `--size WxH`: initial window size in logical px.
//!
//! A flag value that cannot be read stops with a usage error (exit code 2).

use std::{io::Write, path::PathBuf, time::Instant};

use gpui_kit::*;
use graft_tokens as tk;
use graft_ui::canvas::viewport::Lod;
use graft_ui::media::audio::{AudioLayout, AudioPlayer};
use graft_ui::media::kind::VALUE_MIME;
use graft_ui::media::video::{self, PlayerLayout, VideoPlayer, VideoSource, budget};
use graft_ui::media::{CompareMode, CompareView, MediaSource, StillLayout, StillViewer};
use graft_ui::theme::{self, StyledExt};
use graft_ui::{actions, assets};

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

enum Player {
    Video(Entity<VideoPlayer>),
    Audio(Entity<AudioPlayer>),
    Still(Entity<StillViewer>),
    Compare(Entity<CompareView>),
}

struct Slot {
    name: String,
    player: Player,
    /// Dock-size panel instead of a node card.
    dock: bool,
    shown: bool,
}

impl Slot {
    /// This player's reading: present intervals, clock, and what the audio sink received.
    fn sample(&self, cx: &mut App) -> serde_json::Value {
        let (name, dock) = (&self.name, self.dock);
        match &self.player {
            Player::Video(player) => player.update(cx, |p, _| {
                let mut iv = p.take_intervals();
                iv.sort_by(f64::total_cmp);
                let ms = |q: f64| iv.get(((iv.len() as f64 - 1.0) * q).round() as usize).map_or(0.0, |v| v * 1e3);
                let mean = if iv.is_empty() { 0.0 } else { iv.iter().sum::<f64>() / iv.len() as f64 * 1e3 };
                let drift = p.take_drift();
                let (loaded, sink) = p.audio_delivery();
                let drift_ms = |f: &dyn Fn(f64, f64) -> f64, init: f64| round2(drift.iter().fold(init, |a, d| f(a, d * 1e3)));
                serde_json::json!({
                    "name": name, "state": format!("{:?}", p.state()), "visible": p.visible(),
                    "decoding": p.decoding(), "frame": p.shown_index(), "pos_s": (p.position() * 1e3).round() / 1e3,
                    "decode": p.shown_size().map(|(w, h)| format!("{w}x{h}")),
                    "presented": p.stats.presented, "dropped": p.stats.dropped, "loops": p.stats.loops,
                    "presents": iv.len(), "interval_ms": { "mean": round2(mean), "p50": round2(ms(0.5)), "p95": round2(ms(0.95)), "max": round2(ms(1.0)) },
                    "audio": { "loaded": loaded, "problem": p.audio_problem(), "sink": sink_name(&sink), "out_rate": sink.out_rate,
                        "delivered_frames": sink.delivered_frames, "delivered_s": round2(sink.delivered_frames as f64 / f64::from(sink.out_rate.max(1))),
                        "peak": round2(f64::from(sink.peak)), "av_offset_ms": p.av_offset().map(|o| round2(o * 1e3)),
                        "drift_ms": { "presents": drift.len(), "min": drift_ms(&f64::min, f64::MAX), "max": drift_ms(&f64::max, f64::MIN),
                            "max_abs": drift_ms(&|a, d| a.max(d.abs()), 0.0) } },
                })
            }),
            Player::Still(viewer) => viewer.update(cx, |v, _| {
                serde_json::json!({ "name": name, "items": v.len(), "selected": v.selected(), "visible": v.visible(), "textures": { "full": v.held_textures().0, "poster": v.held_textures().1 },
                    "preferred_height": round2(f64::from(v.preferred_height(if dock { StillLayout::dock() } else { StillLayout::node_body() }.width))) })
            }),
            Player::Compare(view) => view.update(cx, |v, cx| {
                let width = if dock { PlayerLayout::dock() } else { PlayerLayout::node_body() }.width;
                let video = v.video_readout(cx);
                serde_json::json!({ "name": name, "mode": v.mode().input_value(), "wipe": round2(f64::from(v.wipe_position())),
                    "opacity": round2(f64::from(v.opacity())), "gain": v.gain().label(), "textures": v.held_textures(), "pair": v.selected(),
                    "visible": v.visible(), "preferred_height": round2(f64::from(v.preferred_height(width))),
                    "video": video.map(|(t, a, b, playing)| serde_json::json!({ "time_s": round2(t), "frame_a": a, "frame_b": b, "playing": playing })) })
            }),
            Player::Audio(player) => player.update(cx, |p, _| {
                let sink = p.delivery();
                serde_json::json!({
                    "name": name, "state": format!("{:?}", p.state()), "visible": p.visible(),
                    "pos_s": round2(p.position()), "duration_s": round2(p.duration()),
                    "audio": { "sink": sink_name(&sink), "out_rate": sink.out_rate, "delivered_frames": sink.delivered_frames,
                        "delivered_s": round2(sink.delivered_frames as f64 / f64::from(sink.out_rate.max(1))), "peak": round2(f64::from(sink.peak)) },
                })
            }),
        }
    }

    fn set_visible(&self, visible: bool, cx: &mut App) {
        match &self.player {
            Player::Video(p) => p.update(cx, |p, cx| p.set_visible(visible, cx)),
            Player::Audio(p) => p.update(cx, |p, cx| p.set_visible(visible, cx)),
            Player::Still(p) => p.update(cx, |p, cx| p.set_visible(visible, cx)),
            Player::Compare(p) => p.update(cx, |p, cx| p.set_visible(visible, cx)),
        }
    }

    fn body(&self) -> AnyElement {
        match &self.player {
            Player::Video(p) => p.clone().into_any_element(),
            Player::Audio(p) => p.clone().into_any_element(),
            Player::Still(p) => p.clone().into_any_element(),
            Player::Compare(p) => p.clone().into_any_element(),
        }
    }
}

fn sink_name(sink: &graft_ui::media::audio::DeliveryStats) -> &'static str {
    if sink.out_rate == 0 {
        "none"
    } else if sink.null_sink {
        "null"
    } else {
        "device"
    }
}

struct Lab {
    slots: Vec<Slot>,
    log: Option<std::fs::File>,
    started: Instant,
    readings: u32,
    quit_after: Option<u32>,
    summary: String,
    _sampler: Task<()>,
}

impl Lab {
    fn new(
        source: Option<VideoSource>,
        audio: Vec<PathBuf>,
        stills: Vec<(String, Vec<MediaSource>)>,
        compares: Vec<Compare>,
        players: usize,
        budget_mode: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let (autoplay, looping) = (flag("--autoplay"), !flag("--no-loop"));
        let mut slots: Vec<Slot> = source
            .into_iter()
            .flat_map(|source| (0..players).map(move |n| (source.clone(), n)))
            .map(|(source, n)| {
                let (name, layout, dock) = match (budget_mode, n) {
                    (true, n) => (format!("node {}", n + 1), PlayerLayout::node_body(), false),
                    (false, 0) => ("node".to_owned(), PlayerLayout::node_body(), false),
                    (false, _) => ("dock".to_owned(), PlayerLayout::dock(), true),
                };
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
                    player: Player::Video(player),
                    dock,
                    shown: true,
                }
            })
            .collect();
        for (n, path) in audio.iter().enumerate() {
            let file = path
                .file_name()
                .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
            for (kind, layout, dock) in [
                ("node", AudioLayout::node_body(), false),
                ("dock", AudioLayout::dock(), true),
            ] {
                let player = cx.new(|cx| {
                    let mut p = AudioPlayer::new(layout, cx);
                    p.set_looping(looping, cx);
                    p.set_source(path, cx);
                    if autoplay {
                        p.play(cx);
                    }
                    p
                });
                slots.push(Slot {
                    name: format!("audio {} {kind} {file}", n + 1),
                    player: Player::Audio(player),
                    dock,
                    shown: true,
                });
            }
        }
        let lod = parsed("--lod", "full, compact or silhouette", |s| match s {
            "full" => Some(Lod::Full),
            "compact" => Some(Lod::Compact),
            "silhouette" => Some(Lod::Silhouette),
            _ => None,
        })
        .unwrap_or(Lod::Full);
        for (name, sources) in stills {
            for (kind, layout, dock) in [
                ("node", StillLayout::node_body(), false),
                ("dock", StillLayout::dock(), true),
            ] {
                let sources = sources.clone();
                let viewer = cx.new(|cx| {
                    let mut v = StillViewer::new(layout, cx);
                    v.set_lod(lod, cx);
                    v.set_sources(sources, cx);
                    v
                });
                slots.push(Slot {
                    name: format!("{name} {kind}"),
                    player: Player::Still(viewer),
                    dock,
                    shown: true,
                });
            }
        }
        let start_mode = parsed("--mode", "wipe, side, diff or onion", |s| match s {
            "wipe" => Some(CompareMode::Wipe),
            "side" => Some(CompareMode::SideBySide),
            "diff" => Some(CompareMode::Difference),
            "onion" => Some(CompareMode::Onion),
            _ => None,
        })
        .unwrap_or(CompareMode::Wipe);
        let start_wipe = parsed("--wipe", "a fraction from 0 to 1", |s| {
            s.parse::<f32>().ok().filter(|f| (0.0..=1.0).contains(f))
        });
        for compare in compares {
            for (kind, layout, dock) in [
                ("node", PlayerLayout::node_body(), false),
                ("dock", PlayerLayout::dock(), true),
            ] {
                let compare = compare.clone();
                let view = cx.new(|cx| {
                    let mut v = CompareView::new(layout, cx);
                    v.set_lod(lod, cx);
                    match compare {
                        Compare::Images(a, b) => v.set_images(a, b, start_mode, cx),
                        Compare::Videos(a, b) => {
                            v.set_videos(a, b, start_mode, cx);
                            if autoplay {
                                v.play(cx);
                            }
                        }
                    }
                    if let Some(f) = start_wipe {
                        v.set_wipe(f, cx);
                    }
                    v
                });
                slots.push(Slot {
                    name: format!("compare {kind}"),
                    player: Player::Compare(view),
                    dock,
                    shown: true,
                });
            }
        }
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
        let players: Vec<serde_json::Value> =
            self.slots.iter().map(|slot| slot.sample(cx)).collect();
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
        slot.set_visible(shown, cx);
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
                    .child(if matches!(slot.player, Player::Compare(_)) {
                        "Compare".to_owned()
                    } else if matches!(slot.player, Player::Audio(_)) {
                        "Preview Audio".to_owned()
                    } else if matches!(slot.player, Player::Still(_)) {
                        format!("Preview ({})", slot.name)
                    } else {
                        format!("Preview Video ({})", slot.name)
                    }),
            )
            .child(self.header_button(index, cx));
        let mut body = div().p(theme::px_space(tk::Space::S));
        if slot.shown {
            body = body.child(slot.body());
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
            body = body.child(slot.body());
        }
        div()
            .flex_none()
            .w(px(graft_ui::media::dock_width()))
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
            row = row.child(if !self.slots[index].dock {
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
                    .child("media_lab: video, audio and still viewers"),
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

/// `PATH[@mask|@latent|@value]` as a media source (the extension gives the mime).
fn still_source(spec: &str) -> MediaSource {
    let (path, role) = spec.rsplit_once('@').unwrap_or((spec, ""));
    let path = PathBuf::from(path);
    let mut source = MediaSource::from_path(&path);
    match role {
        "" => {}
        "mask" => source.meta = serde_json::json!({ "role": "mask" }),
        "latent" => source.meta = serde_json::json!({ "role": "latent_preview" }),
        "value" => source.mime = VALUE_MIME.to_owned(),
        other => usage_error(&format!("unknown role suffix @{other}")),
    }
    source
}

/// Every `--still` (one viewer each) and `--list` (one viewer with all its items).
fn still_args() -> Vec<(String, Vec<MediaSource>)> {
    let mut out = Vec::new();
    for w in args().windows(2) {
        match w[0].as_str() {
            "--still" => out.push((
                w[1].rsplit('/').next().unwrap_or(&w[1]).to_owned(),
                vec![still_source(&w[1])],
            )),
            "--list" => out.push((
                format!("list of {}", w[1].split(',').count()),
                w[1].split(',').map(still_source).collect(),
            )),
            _ => {}
        }
    }
    out
}

/// A compare to show: two image lists (batches paired by index) or two clips.
#[derive(Clone)]
enum Compare {
    Images(Vec<MediaSource>, Vec<MediaSource>),
    Videos(VideoSource, VideoSource),
}

/// Every `--compare A,B` and `--compare-video A,B`.
fn compare_args() -> Vec<Compare> {
    let side = |s: &str| {
        s.split('+')
            .map(|p| MediaSource::from_path(PathBuf::from(p)))
            .collect::<Vec<_>>()
    };
    let mut out = Vec::new();
    for w in args().windows(2) {
        let (Some((a, b)), true) = (w[1].split_once(','), w[0].starts_with("--compare")) else {
            continue;
        };
        out.push(match w[0].as_str() {
            "--compare" => Compare::Images(side(a), side(b)),
            "--compare-video" => Compare::Videos(
                VideoSource {
                    path: PathBuf::from(a),
                    poster: None,
                },
                VideoSource {
                    path: PathBuf::from(b),
                    poster: None,
                },
            ),
            _ => continue,
        });
    }
    out
}

fn main() {
    let audio: Vec<PathBuf> = args()
        .windows(2)
        .filter(|w| w[0] == "--audio")
        .map(|w| PathBuf::from(&w[1]))
        .collect();
    if flag("--audio") && audio.is_empty() {
        usage_error("--audio needs a value");
    }
    let source = value("--clip").map(|clip| VideoSource {
        path: PathBuf::from(clip),
        poster: value("--poster").map(PathBuf::from),
    });
    let stills = still_args();
    let compares = compare_args();
    if source.is_none() && audio.is_empty() && stills.is_empty() && compares.is_empty() {
        usage_error(
            "--clip FILE, --audio FILE, --still FILE or --list A,B, --compare A,B or --compare-video A,B is required",
        );
    }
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
                cx.new(|cx| {
                    Lab::new(
                        source,
                        audio,
                        stills,
                        compares,
                        players,
                        budget_players.is_some(),
                        window,
                        cx,
                    )
                })
            })
            .detach_and_log_err(cx);
        });
}
