//! The native UI on gpui-kit. Draws and turns input into edit operations; it never owns graph state
//! (the core session does). The window is a menu row, a left sidebar (workflows, frames), the workspace
//! (workflow tabs over the graph canvas), a right sidebar (outputs, models), a bottom panel (queue, log) and a
//! status bar.
use gpui_kit::*;
use graft_core::{EngineApi, LocalEngine};
use graft_tokens as tk;
use std::{path::PathBuf, sync::Arc};

// The development examples (`--features dev`) reach into these modules; the shipped build keeps them private.
macro_rules! dev_pub {
    ($($m:ident),* $(,)?) => {
        $(#[cfg(feature = "dev")] pub mod $m; #[cfg(not(feature = "dev"))] mod $m;)*
    };
}
dev_pub!(actions, assets, canvas, media, prefs, start, theme, viewer);

mod about;
mod approvals;
mod arrangement;
pub mod assets_tab;
mod assistant;
#[allow(dead_code)]
mod awake;
mod batch;
mod bridge;
mod chrome;
#[cfg(feature = "dev")]
pub mod dev;
#[allow(dead_code)]
mod diagnostics;
mod dialog;
mod display;
mod docops;
mod editor;
mod feed;
mod fields_editor;
mod file_dialog;
mod folders;
mod follow;
mod frame;
mod frames;
mod gallery;
#[allow(dead_code)]
mod help;
#[allow(dead_code)]
mod history;
mod icons;
#[allow(dead_code)]
mod import;
mod interface;
mod kept;
mod layout_store;
#[allow(dead_code)]
mod library;
mod logs;
mod memory;
mod menu;
mod menubar;
mod menus;
mod message;
mod models;
mod mounts;
mod moving;
#[allow(dead_code)]
mod notify;
mod numeric;
mod opener;
#[cfg(test)]
mod opener_tests;
mod pace;
mod pages;
mod panels;
#[allow(dead_code)]
mod pick;
mod pick_list;
mod plain;
mod plugins;
#[allow(dead_code)]
mod popup;
#[allow(dead_code)]
mod queue;
mod recipes;
mod repair;
mod rows;
mod rt;
mod run_widget;
mod runs;
mod setup;
mod shell;
mod snack;
mod spinner;
mod tab_store;
mod theme_map;
mod tip;
mod titlebar;
mod unsaved;
mod updates;
mod widgets;
mod workflows;
mod workspace;

#[cfg(feature = "dev")]
pub use bridge::EngineBridge;
use bridge::EngineBridge as Bridge;
pub use bridge::set_log_file;
pub use message::show_start_failure;
use shell::Shell;
pub use updates::apply_on_exit;

/// What the app opens with besides the engine.
#[derive(Default)]
pub struct Launch {
    pub engine: Option<Arc<LocalEngine>>,
    /// Open these files as File > Open would (`graft <file>…`).
    pub open: Vec<PathBuf>,
    /// Open the start screen (templates, recent graphs) when there is nothing else to show.
    pub start_screen: bool,
    /// Called as soon as it is certain that the app quits, before anything is saved and the window goes.
    pub on_quit: Option<Box<dyn FnOnce()>>,
    /// Start-up presets of the development examples (window size, fixture, dialogs open at launch).
    #[cfg(feature = "dev")]
    pub dev: dev::Presets,
}

struct OnQuit(Option<Box<dyn FnOnce()>>);
impl Global for OnQuit {}

/// The app is going to quit, nothing stops it any more: calls `Launch::on_quit`, once.
pub(crate) fn quitting(cx: &mut App) {
    if cx.has_global::<OnQuit>()
        && let Some(call) = cx.global_mut::<OnQuit>().0.take()
    {
        call();
    }
}

/// Open the main window and run the event loop. Blocks until the app quits.
pub fn run_with(launch: Launch) {
    let Launch {
        engine,
        open,
        start_screen,
        on_quit,
        ..
    } = launch;
    #[cfg(feature = "dev")]
    let dev::Presets {
        events,
        data_dir,
        window_size,
        canvas,
        assistant,
        assistant_card,
        assistant_program,
        assistant_demo,
        mut at_launch,
    } = launch.dev;
    #[cfg(not(feature = "dev"))]
    let (events, data_dir, window_size, canvas): (
        Option<async_channel::Receiver<graft_core::EngineEvent>>,
        Option<PathBuf>,
        Option<(f32, f32)>,
        _,
    ) = (None, None, None, canvas::CanvasOptions::default());
    // The start screen greets a launch with nothing to show: no file named and no document handed over.
    let start_screen = start_screen
        && open.is_empty()
        && engine.as_ref().is_none_or(|e| e.document_ids().is_empty());
    gpui_kit::application()
        .with_assets(assets::AppAssets)
        .run(move |cx: &mut App| {
            if let Err(e) = assets::register_fonts(cx) {
                tracing::error!("could not register the vendored fonts: {e}");
            }
            gpui_kit::init(cx);
            // The kit follows the system's setting; this is for a desktop that has none.
            if std::env::var_os("GRAFT_REDUCED_MOTION").is_some() {
                gpui_kit::base::set_reduce_motion_preference(
                    gpui_kit::base::ReduceMotionPreference::Reduce,
                    cx,
                );
            }
            theme::apply(cx);
            actions::install(cx);
            menus::install(cx);
            viewer::install_keys(cx);
            mounts::install(cx);
            cx.set_global(OnQuit(on_quit));
            cx.on_app_quit(|cx| {
                quitting(cx);
                std::future::ready(())
            })
            .detach();

            if let Some(engine) = &engine {
                panels::set_assistant(engine.config.assistant.enabled);
                #[cfg(feature = "dev")]
                if let Some(scene) = assistant_demo {
                    assistant::demo_scene(scene);
                }
                // A PC with the card the picture asks for, or none.
                #[cfg(feature = "dev")]
                let pc = assistant_card.map(|card| {
                    let card = card.map(|(name, mib)| graft_core::host::Card {
                        name,
                        total: mib << 20,
                    });
                    graft_assistant::models::Pc::with(card.into_iter().collect(), 64 << 30)
                });
                #[cfg(feature = "dev")]
                match (assistant, pc) {
                    (Some(answers), pc) => {
                        let scripted =
                            dev::assistant(engine.clone(), answers, assistant_program.clone());
                        let scripted = match pc {
                            Some(pc) => scripted.on(pc),
                            None => scripted,
                        };
                        // It goes by the name of the model the config chooses.
                        let choice = &engine.config.assistant;
                        if assistant_program.is_none() {
                            scripted.use_model(graft_assistant::models::Choice::from(choice));
                        }
                        assistant::share(scripted, cx);
                    }
                    (None, Some(pc)) => {
                        let choice =
                            graft_assistant::models::Choice::from(&engine.config.assistant);
                        let real = graft_assistant::Assistant::new(engine.clone(), choice).on(pc);
                        assistant::share(real, cx);
                    }
                    (None, None) => {}
                }
            }
            // The ffmpeg and ffprobe paths of the config's [media] table reach the media viewers (contract §7).
            if let Some(engine) = &engine {
                engine.set_network(&graft_core::sources::NetworkSettings::load());
                let media = engine
                    .config
                    .media
                    .with_managed(&engine.config.data_dir.join("bin"));
                media::ffmpeg::configure(media::MediaConfig {
                    ffmpeg: media.ffmpeg,
                    ffprobe: media.ffprobe,
                });
            }
            let data_dir = layout_store::resolve_data_dir(
                data_dir
                    .as_deref()
                    .or_else(|| engine.as_ref().map(|e| e.config.data_dir.as_path())),
            );
            let store = layout_store::LayoutStore::in_data_dir(&data_dir);
            let canvas = canvas.with_settings_in(&data_dir);
            // The saved interface scale and contrast, before the first window draws.
            prefs::appearance::init(&data_dir, cx);
            // The 3D viewer's display mode and toggles, as last chosen.
            media::mesh::look::init(&data_dir);
            let events = match &engine {
                Some(e) => match events {
                    None => Some(e.subscribe()),
                    Some(feed) => Some(dev_feed(e.subscribe(), feed)),
                },
                None => events,
            };
            let (width, height) =
                window_size.unwrap_or((tk::window::DEFAULT_WIDTH, tk::window::DEFAULT_HEIGHT));
            let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
            #[allow(unused_mut)]
            let mut options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(tk::window::MIN_WIDTH), px(tk::window::MIN_HEIGHT))),
                // The Wayland/X11 application id: the desktop entry (`assets/graft.desktop`, StartupWMClass=graft) maps it to the `graft` icon.
                app_id: Some("graft".into()),
                // What moves while a workflow runs stays smooth in a window you only look at: nothing else asks for
                // frames.
                inactive_frame_interval: None,
                titlebar: Some(TitlebarOptions {
                    title: Some(about::PRODUCT.into()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            // Windows: the menu row is the title bar (gpui-component's TitleBar draws the window controls).
            #[cfg(target_os = "windows")]
            titlebar::own_title_bar(&mut options, about::PRODUCT);
            gpui_kit::open_window(options, cx, move |window, cx| {
                let bridge = cx.new(|cx| Bridge::new(engine, events, cx));
                cx.new(|cx| {
                    let mut shell = Shell::new(bridge, store, canvas, window, cx);
                    // Documents already open in the engine (handed over from a headless session, or opened by an agent
                    // before the window) get their tabs, then the workflows that were open last time.
                    shell.graph_do(cx, |c, _| c.hold_notices());
                    shell.graph_do(cx, |c, cx| c.adopt_open_documents(cx));
                    let restored = shell.restore_tabs(cx);
                    let page = shell.restore_pages(window, cx);
                    if start_screen && restored == 0 && !page {
                        shell.show_start_first(window, cx);
                    }
                    #[cfg(feature = "dev")]
                    at_launch.before_open(&mut shell, window, cx);
                    for path in open {
                        shell.open_any(path, cx);
                    }
                    if let Some(said) = graft_core::program_folder::take_notice() {
                        // The canvas toast shows over the start screen too.
                        shell.graph_do(cx, |c, cx| c.tell(said, cx));
                    }
                    // What the launch-time opens said (a ComfyUI file, a missing file) shows once the window draws.
                    shell.graph_do(cx, |c, cx| c.release_notices(cx));
                    #[cfg(feature = "dev")]
                    at_launch.after_open(&mut shell, window, cx);
                    shell
                })
            })
            .detach_and_log_err(cx);
        });
}

/// The events of the engine and those of a dev feed, as one stream.
fn dev_feed(
    engine: async_channel::Receiver<graft_core::EngineEvent>,
    feed: async_channel::Receiver<graft_core::EngineEvent>,
) -> async_channel::Receiver<graft_core::EngineEvent> {
    let (tx, both) = async_channel::unbounded();
    for from in [engine, feed] {
        let tx = tx.clone();
        std::thread::spawn(move || {
            while let Ok(event) = from.recv_blocking() {
                if tx.send_blocking(event).is_err() {
                    break;
                }
            }
        });
    }
    both
}
