//! The shared controls in every state, made by hand: for the tests and for pictures (`dev_app --library-controls SCENE`,
//! development builds). Nothing is downloaded; sizes, speeds and times are examples.
//!
//! Scenes: `downloads` (the Downloads page), `cards` (cards, versions, tables, buttons), `panel` (the real Models panel with
//! these downloads), `question-licence`, `question-token`, `question-space` (the one question before a download).

use graft_core::{
    Preparation, PrepareFile, PrepareFileState, PrepareHelp, PrepareProblem, PrepareState,
};
#[cfg(feature = "dev")]
use graft_core::{PrepareDownload, PreparePlan};
use graft_graph::Origin;
use graft_types::{LicenseInfo, LicenseTerms};

const MB: u64 = 1_000_000;

fn file(title: &str, mb: u64, done_mb: u64, state: PrepareFileState) -> PrepareFile {
    PrepareFile {
        plugin: "graft.example".into(),
        model: title.to_lowercase().replace(' ', "-"),
        title: title.into(),
        bytes: mb * MB,
        done_bytes: done_mb * MB,
        state,
        note: None,
        problem: None,
    }
}

fn download(title: &str, state: PrepareState, files: Vec<PrepareFile>) -> Preparation {
    Preparation {
        id: format!("demo-{}", title.to_lowercase().replace(' ', "-")),
        graph: String::new(),
        doc: None,
        title: title.into(),
        state,
        done_bytes: files.iter().map(|f| f.done_bytes).sum(),
        total_bytes: files.iter().map(|f| f.bytes).sum(),
        files,
        python: None,
        bytes_per_sec: 0,
        seconds_left: None,
        ready: false,
        problems: Vec::new(),
        then_run: false,
        jobs: Vec::new(),
        origin: Origin::Ui,
        turn: None,
        card: None,
        ended_ms: None,
        stopping: false,
        removed_bytes: 0,
    }
}

/// Every state a download can be in, with the maker of each.
pub(crate) fn downloads(now_ms: u64) -> Vec<(Preparation, &'static str)> {
    use PrepareFileState as F;
    use PrepareState as S;
    let one =
        |title: &str, mb, done, state, f| download(title, state, vec![file(title, mb, done, f)]);
    let mut running = download(
        "LTX-2.5",
        S::Downloading,
        vec![
            file("LTX-2.5 distilled 22B (Q3)", 12_000, 7_440, F::Downloading),
            file(
                "Gemma 4 12B text encoder for LTX-2.5",
                26_000,
                0,
                F::Waiting,
            ),
            file("LTX-2.5 video VAE", 1_500, 1_500, F::Done),
            file("LTX-2.5 audio VAE", 365, 365, F::Done),
        ],
    );
    (running.bytes_per_sec, running.seconds_left) = (48 * MB, Some(600));
    let mut lost = one("Krea 2 Turbo", 7_700, 2_100, S::Downloading, F::Downloading);
    lost.files[0].note = Some("Connection lost, trying again in 4 s".into());
    let waiting = one("Qwen-Image VAE", 254, 0, S::Downloading, F::Waiting);
    let mut unknown = one("style.safetensors", 0, 0, S::Downloading, F::Downloading);
    unknown.files[0].done_bytes = 84 * MB;
    (unknown.done_bytes, unknown.bytes_per_sec) = (84 * MB, 12 * MB);
    let paused = one("Wan 2.2 5B", 14_000, 5_100, S::Paused, F::Waiting);
    let mut pausing = one("ACE-Step 1.5", 6_300, 900, S::Paused, F::Waiting);
    pausing.stopping = true;
    let failed = |title: &str, mb, done, help, message: &str| {
        let mut p = one(title, mb, done, S::Failed, F::Failed);
        p.files[0].problem = Some(PrepareProblem {
            help,
            message: message.into(),
        });
        p
    };
    let page = "https://huggingface.co/ideogram-ai/example".to_owned();
    let token = failed(
        "Ideogram 4.6 dev",
        9_800,
        0,
        PrepareHelp::Token { page },
        "Needs your own access: accept the terms on Hugging Face, then add a token.",
    );
    let network = failed(
        "HunyuanVideo 1.5",
        21_000,
        8_000,
        PrepareHelp::Retry,
        "The connection to huggingface.co was lost. What has arrived is kept.",
    );
    let full = failed(
        "Qwen3-TTS",
        4_500,
        1_200,
        PrepareHelp::DownloadFolder,
        "The disk is full: Qwen3-TTS needs 3.3 GB more in /models, Graft leaves 20 GB free, and 21 GB are free. Free some space, or choose another download folder in Preferences > Models.",
    );
    let mut cancelled = one("OmniVoice", 2_900, 0, S::Cancelled, F::Waiting);
    cancelled.removed_bytes = 1_200 * MB;
    let ended = |title: &str, mb, before_ms: u64| {
        let mut p = one(title, mb, mb, S::Done, F::Done);
        p.ended_ms = Some(now_ms.saturating_sub(before_ms));
        p
    };
    let hour = 3_600_000;
    vec![
        (running, "Lightricks"),
        (lost, "Krea"),
        (waiting, "Qwen (Alibaba)"),
        (unknown, "A link"),
        (paused, "Wan (Alibaba)"),
        (pausing, "ACE-Step"),
        (token, "Ideogram"),
        (network, "Tencent"),
        (full, "Qwen (Alibaba)"),
        (cancelled, "k2-fsa"),
        (ended("Kokoro 82M", 357, 26 * hour), "hexgrad"),
        (ended("Z-Image Turbo", 9_100, hour / 60), "Tongyi-MAI"),
    ]
}

pub(crate) fn licence(terms: LicenseTerms) -> LicenseInfo {
    let (name, plain) = match terms {
        LicenseTerms::Free => ("apache-2.0", "Free to use, also commercially"),
        LicenseTerms::Limits => (
            "example-community",
            "Commercial use only below 1 million USD yearly revenue",
        ),
        LicenseTerms::NonCommercial => ("example-research", "Not for commercial use"),
    };
    LicenseInfo {
        name: name.into(),
        url: Some("https://huggingface.co/krea/example/blob/main/LICENSE".into()),
        plain: plain.into(),
        terms: Some(terms),
        ..Default::default()
    }
}

/// What the question is about: a licence with limits, a missing token, or a disk that is too small.
#[cfg(feature = "dev")]
pub(crate) fn plan(what: &str) -> PreparePlan {
    let row = |title: &str, mb: u64, terms| PrepareDownload {
        plugin: "graft.example".into(),
        model: title.into(),
        title: title.into(),
        file: "model.safetensors".into(),
        bytes: mb * MB,
        left_bytes: mb * MB,
        source: "huggingface.co/krea/example".into(),
        page: Some("https://huggingface.co/krea/example".into()),
        license: Some(licence(terms)),
        gated: what == "token",
        needs_token: what == "token",
        why: String::new(),
        inputs: Vec::new(),
        optional: false,
        chosen: true,
        others: Vec::new(),
    };
    let mut downloads = vec![row("Krea 2 Turbo (nvfp4)", 7_700, LicenseTerms::Limits)];
    if what != "token" {
        downloads.push(row("Qwen3-VL-4B text encoder", 4_900, LicenseTerms::Free));
    }
    PreparePlan {
        title: "Krea 2 Turbo".into(),
        download_bytes: downloads.iter().map(|d| d.left_bytes).sum(),
        downloads,
        folder: "/models".into(),
        free_bytes: Some(if what == "space" { 21_000 * MB } else { 120_000 * MB }),
        keep_free: 20_000 * MB,
        blocked: (what == "space").then(|| PrepareProblem {
            help: PrepareHelp::DownloadFolder,
            message: "Not enough space: 13 GB are needed in /models, Graft leaves 20 GB free, and 21 GB are free. Free some space, or choose another download folder in Preferences > Models.".into(),
        }),
        ..PreparePlan::default()
    }
}

#[cfg(feature = "dev")]
pub(crate) use gallery::show;

#[cfg(feature = "dev")]
mod gallery {
    use super::*;
    use crate::models::controls as c;
    use crate::shell::Shell;
    use crate::theme::{self, StyledExt};
    use crate::widgets::{ButtonKind, button, icon_text_button, text_button};
    use gpui_kit::*;
    use graft_core::Fit;
    use graft_tokens as tk;
    use std::rc::Rc;

    /// Puts a scene on screen.
    pub(crate) fn show(
        scene: &str,
        shell: &mut Shell,
        window: &mut Window,
        cx: &mut Context<Shell>,
    ) {
        let now = jiff::Timestamp::now().as_millisecond().max(0) as u64;
        match scene.strip_prefix("question-") {
            Some(what) => {
                let title = "Krea 2 Turbo".to_owned();
                crate::models::downloads::show_question(title, plan(what), window, cx);
            }
            None if scene == "panel" => {
                let engine = shell.bridge.read(cx).engine().cloned();
                for (p, _) in downloads(now) {
                    if let Some(engine) = &engine {
                        engine.show_preparation(p);
                    }
                }
                shell.show_panel(crate::panels::PanelKind::Models, window, cx);
            }
            None => {
                let cards = scene == "cards";
                crate::dialog::open(window, cx, move |_, _, _| Gallery { cards, now });
            }
        }
    }

    struct Gallery {
        cards: bool,
        now: u64,
    }

    fn page() -> Stateful<Div> {
        div()
            .id("library-controls")
            .size_full()
            .overflow_y_scroll()
            .occlude()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .p(theme::px_space(tk::Space::Xxl))
            .bg(theme::color(tk::ColorRole::Background))
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Foreground))
    }

    fn heading(text: &'static str) -> Div {
        div().type_role(tk::TypeRole::Title).child(text)
    }

    fn line() -> Div {
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::M))
    }

    impl Gallery {
        fn downloads(&self) -> Stateful<Div> {
            let all = downloads(self.now);
            let plain: Vec<Preparation> = all.iter().map(|(p, _)| p.clone()).collect();
            let maker = |id: &str| all.iter().find(|(p, _)| p.id == id).map(|(_, m)| *m);
            let (open, over) = crate::models::downloads::sorted(&plain);
            let top = line()
                .justify_between()
                .child(heading("Downloads"))
                .children(c::pause_all(&plain));
            let cards = open.into_iter().map(|p| {
                let then = "Then opens “LTX-2.5 text to video with sound”";
                let then = (p.title == "LTX-2.5").then(|| then.into());
                c::download_card(p, maker(&p.id), then).flex_none()
            });
            let rows = over.into_iter().map(|p| {
                let done = p.state == PrepareState::Done;
                let open: Option<c::Open> =
                    done.then(|| Rc::new(|_: &mut Window, _: &mut App| {}) as _);
                c::finished_row(p, maker(&p.id), open)
            });
            page()
                .child(top)
                .children(cards)
                .child(c::finished_heading())
                .child(c::table(rows).flex_none())
        }

        fn cards(&self) -> Stateful<Div> {
            let all = [
                (
                    "Z-Image Turbo",
                    "Tongyi-MAI",
                    Fit::Fits,
                    LicenseTerms::Free,
                    0,
                    9_100,
                ),
                (
                    "Wan 2.2 A14B",
                    "Wan (Alibaba)",
                    Fit::Slower,
                    LicenseTerms::Free,
                    28_000,
                    28_000,
                ),
                (
                    "Krea 2 Turbo",
                    "Krea",
                    Fit::Fits,
                    LicenseTerms::Limits,
                    5_300,
                    13_000,
                ),
                (
                    "OmniVoice",
                    "k2-fsa",
                    Fit::NoCard,
                    LicenseTerms::NonCommercial,
                    2_900,
                    2_900,
                ),
            ];
            let cards =
                all.into_iter()
                    .enumerate()
                    .map(|(ix, (title, maker, fit, terms, left, whole))| {
                        let (label, kind) = match left {
                            0 => ("Open", ButtonKind::Secondary),
                            _ => ("Try it", ButtonKind::Primary),
                        };
                        c::card()
                            .w(theme::px_size(tk::Size::PanelMinWidth))
                            .flex_1()
                            .gap(theme::px_space(tk::Space::S))
                            .p(theme::px_space(tk::Space::M))
                            .child(
                                line()
                                    .child(c::tile(None, maker, tk::library::TILE_CARD))
                                    .child(
                                        div()
                                            .child(heading(title))
                                            .child(c::small(maker, tk::ColorRole::Muted)),
                                    ),
                            )
                            .child(line().child(c::tag("fast")).child(c::tag("photo")))
                            .child(c::about_line(Some(fit), Some(&licence(terms))))
                            .child(
                                line()
                                    .justify_between()
                                    .child(c::size_line(left * MB, whole * MB, false))
                                    .child(button(("try", ix), label, kind, true)),
                            )
                    });
            let all = downloads(self.now);
            let live = |at: usize| c::Live {
                download: all[at].0.clone(),
                at: 0,
            };
            let states = [
                None,
                Some(live(3)),
                Some(live(4)),
                Some(live(5)),
                Some(live(6)),
                Some(live(0)),
            ];
            let states = states.into_iter().enumerate().map(|(ix, live)| {
                c::table_row().child(div().w(theme::scaled(tk::dialog::SMALL)).child(
                    c::download_button(
                        ("live", ix),
                        "Download (7.7 GB)",
                        ButtonKind::Primary,
                        live.as_ref(),
                        |_, _| {},
                    ),
                ))
            });
            let kinds = [
                ButtonKind::Primary,
                ButtonKind::Secondary,
                ButtonKind::Danger,
            ];
            let buttons = |enabled: bool| {
                let kinds = kinds.into_iter().enumerate();
                line()
                    .child(if enabled { "Enabled" } else { "Disabled" })
                    .children(kinds.map(move |(ix, kind)| {
                        let id = SharedString::from(format!("b-{enabled}-{ix}"));
                        button(id, format!("{kind:?}"), kind, enabled)
                    }))
                    .child(text_button(
                        SharedString::from(format!("t-{enabled}")),
                        "Words",
                        false,
                        enabled,
                    ))
                    .child(icon_text_button(
                        SharedString::from(format!("i-{enabled}")),
                        crate::icons::Icon::Download,
                        "Icon and words",
                        enabled,
                    ))
            };
            let sizes = [
                tk::library::TILE_LIST,
                tk::library::TILE_CARD,
                tk::library::TILE_DOWNLOAD,
                tk::library::TILE_PAGE,
            ];
            let makers = [
                "Krea",
                "Black Forest Labs",
                "Tencent",
                "ByteDance",
                "Lightricks",
                "LAION",
            ];
            page()
                .child(heading("Cards"))
                .child(line().items_stretch().children(cards))
                .child(heading("A download button, live"))
                .child(c::table(states).flex_none())
                .child(heading("Buttons"))
                .child(buttons(true))
                .child(buttons(false))
                .child(heading("Tiles, tags and the note of a gated model"))
                .child(
                    line()
                        .children(sizes.map(|s| c::tile(Some("krea-2-turbo"), "Krea", s)))
                        .children(makers.map(|m| c::tile(None, m, tk::library::TILE_CARD)))
                        .child(c::tag("nvfp4"))
                        .child(c::link("example", "Read the licence", |_, _| {})),
                )
                .child(c::token_note("Ideogram 4.6 dev"))
        }
    }

    impl Render for Gallery {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            match self.cards {
                true => self.cards(),
                false => self.downloads(),
            }
        }
    }
}
