//! The native UI on gpui-kit. Draws and turns input into edit operations; it never owns graph state
//! (the core session does). A menu row, workflow tabs, the graph canvas and one bottom dock (queue,
//! outputs, log), plus the model browser dialog.
use gpui_kit::*;
use graft_core::{EngineApi, EngineEvent, LocalEngine};
use graft_tokens as tk;
use std::{path::PathBuf, sync::Arc};

pub mod actions;
pub mod approvals;
mod about;
mod arrangement;
pub mod assets;
pub mod bridge;
pub mod display;
pub mod canvas;
mod chrome;
pub mod editor;
pub mod icons;
pub mod layout_store;
pub mod media;
mod memory;
pub mod logs;
pub mod models;
pub mod panels;
pub mod plugins;
mod rt;
pub mod runs;
mod docops;
mod file_dialog;
mod interface;
mod menu;
mod menubar;
mod menus;
pub mod prefs;
pub mod setup;
mod shell;
mod titlebar;
mod unsaved;
pub mod start;
pub mod theme;
mod theme_map;
pub mod viewer;
mod widgets;

pub use bridge::EngineBridge;
pub use shell::Shell;

/// Everything `run` needs besides the engine.
#[derive(Default)]
pub struct Launch {
    /// The engine, or `None` for the engine-less shell (A1–A4 evidence, before the engine lands).
    pub engine: Option<Arc<LocalEngine>>,
    /// Events for the bridge when there is no engine (a dev feed); ignored when `engine` is set.
    pub events: Option<async_channel::Receiver<EngineEvent>>,
    /// Where the UI keeps its files; defaults to `GRAFT_DATA_DIR`, then the platform data dir.
    pub data_dir: Option<PathBuf>,
    /// Initial window size in logical px; defaults to the token size.
    pub window_size: Option<(f32, f32)>,
    /// Node canvas start-up options (fixture, zoom, control set, overlay, evidence probes).
    pub canvas: canvas::CanvasOptions,
    /// Open the start screen (templates, recent graphs) over the window at launch.
    pub start_screen: bool,
    /// Open the Models dialog at launch.
    pub models_dialog: bool,
    /// Open the loader picker for this model kind at launch (a dev preset for the screenshots).
    pub model_picker: Option<String>,
    /// Queue the open graph once the window is up (a dev preset for the run-state evidence).
    pub run_on_start: bool,
    /// Open these files as File > Open would (a dev preset: the headless compositor has no file dialog).
    pub open: Vec<PathBuf>,
    /// Export the open workflow as a bundle to this path once the window is up (same reason).
    pub export_to: Option<PathBuf>,
    /// Open Window > Plugins at launch, optionally with this git source typed in and its versions listed.
    pub plugins_window: Option<Option<String>>,
    /// Open Preferences at this page at launch (a dev preset for the screenshots).
    pub preferences: Option<prefs::Page>,
}

/// Open the main window on `engine` and run the event loop. Blocks until the app quits.
///
/// The binary (`crates/graft`, M3) builds the `LocalEngine` and the `IpcServer` and calls this with
/// `Some`; until M3 lands the app lane launches through `examples/dev_app.rs`, which builds the engine
/// itself (or passes `None` with `--no-engine` before K7). The UI never constructs an engine.
pub fn run(engine: Option<Arc<LocalEngine>>) {
    run_with(Launch { engine, ..Launch::default() });
}

pub fn run_with(launch: Launch) {
    let Launch { engine, events, data_dir, window_size, canvas, start_screen, models_dialog, model_picker, run_on_start, open, export_to, plugins_window, preferences } = launch;
    // The start screen greets a launch with nothing to show: no file named and no document handed over.
    let start_screen = start_screen && open.is_empty() && engine.as_ref().is_none_or(|e| e.document_ids().is_empty());
    gpui_kit::application().with_assets(assets::AppAssets).run(move |cx: &mut App| {
        if let Err(e) = assets::register_fonts(cx) {
            tracing::error!("could not register the vendored fonts: {e}");
        }
        gpui_kit::init(cx);
        theme::apply(cx);
        actions::install(cx);
        menus::install(cx);
        viewer::install_keys(cx);

        // The ffmpeg and ffprobe paths of the config's [media] table reach the media viewers (contract §7).
        if let Some(engine) = &engine {
            media::ffmpeg::configure(media::MediaConfig { ffmpeg: engine.config.media.ffmpeg.clone(), ffprobe: engine.config.media.ffprobe.clone() });
        }
        let data_dir = layout_store::resolve_data_dir(data_dir.as_deref().or_else(|| engine.as_ref().map(|e| e.config.data_dir.as_path())));
        let store = layout_store::LayoutStore::in_data_dir(&data_dir);
        let canvas = canvas.with_settings_in(&data_dir);
        let events = match &engine {
            Some(e) => Some(e.subscribe()),
            None => events,
        };
        let (width, height) = window_size.unwrap_or((tk::window::DEFAULT_WIDTH, tk::window::DEFAULT_HEIGHT));
        let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(tk::window::MIN_WIDTH), px(tk::window::MIN_HEIGHT))),
            // The Wayland/X11 application id: the desktop entry (`assets/graft.desktop`) maps it to `assets/icon.png`.
            app_id: Some("graft".into()),
            titlebar: Some(TitlebarOptions { title: Some(about::PRODUCT.into()), ..Default::default() }),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, move |window, cx| {
            let bridge = cx.new(|cx| EngineBridge::new(engine, events, cx));
            cx.new(|cx| {
                let mut shell = Shell::new(bridge, store, canvas, window, cx);
                if start_screen {
                    shell.show_start_first(window, cx);
                }
                if let Some(page) = preferences {
                    shell.show_prefs(page, window, cx);
                }
                if models_dialog {
                    shell.show_models(true, window, cx);
                }
                if run_on_start {
                    shell.run_graph(cx);
                }
                // Documents already open in the engine (handed over from a headless session, or opened by an agent
                // before the window) get their tabs.
                shell.graph_do(cx, |c, cx| c.adopt_open_documents(cx));
                for path in open {
                    shell.open_any(path, cx);
                }
                if let Some(source) = plugins_window {
                    shell.preset_plugins(source, window, cx);
                }
                if let Some(path) = export_to {
                    docops::preset_export_target(path);
                    shell.export_workflow(cx);
                }
                if let Some(kind) = model_picker {
                    // `dir:<kind>` opens the picker of a ModelDir<kind> input (model folders).
                    let (kind, folder) = match kind.strip_prefix("dir:") {
                        Some(k) => (k.to_owned(), true),
                        None => (kind, false),
                    };
                    shell.show_model_picker(&kind, None, folder, None, gpui_kit::point(theme::px_size(tk::Size::PanelMinWidth), theme::px_space(tk::Space::Xxl)), None, window, cx);
                }
                shell
            })
        })
        .detach_and_log_err(cx);
    });
}
