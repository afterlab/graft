//! Start-up presets for the development examples (`--features dev`): window size, the canvas
//! harness, and dialogs opened at launch for the headless screenshots (which have no file dialog,
//! clipboard or keyboard focus to drive).

use gpui_kit::*;
use graft_core::EngineEvent;
use graft_tokens as tk;
use std::path::PathBuf;

use crate::{canvas, docops, prefs, shell::Shell, theme};

#[derive(Default)]
pub struct Presets {
    /// Events for the bridge when there is no engine (a dev feed); ignored when the engine is set.
    pub events: Option<async_channel::Receiver<EngineEvent>>,
    /// Where the UI keeps its files; defaults to the engine's data folder.
    pub data_dir: Option<PathBuf>,
    /// Initial window size in logical px; defaults to the token size.
    pub window_size: Option<(f32, f32)>,
    /// Node canvas start-up options (fixture, zoom, control set, overlay, probes).
    pub canvas: canvas::CanvasOptions,
    /// Recorded answers in place of a model for the Assistant (with an engine).
    pub assistant: Option<graft_assistant::fake::Fake>,
    /// With recorded answers: the program that plays Codex for the chat (`graft-scripted-agent`), which is then chosen.
    pub assistant_program: Option<std::path::PathBuf>,
    /// The Assistant on a PC with this card (name and MiB of memory) or with none, as the driver would tell: for pictures.
    pub assistant_card: Option<Option<(String, u64)>>,
    /// The state of the downloads and of the Python setup, for pictures (`assistant::models::demo`).
    pub assistant_demo: Option<String>,
    pub at_launch: AtLaunch,
}

/// What opens once the window is up.
#[derive(Default)]
pub struct AtLaunch {
    /// Show the Models panel.
    pub models_dialog: bool,
    /// Open the loader picker for this model kind (`dir:<kind>`: a model-folder input).
    pub model_picker: Option<String>,
    /// Queue the open graph.
    pub run_on_start: bool,
    /// Export the open workflow as a bundle to this path.
    pub export_to: Option<PathBuf>,
    /// Open Window > Plugins, optionally with this git source typed in and its versions listed.
    pub plugins_window: Option<Option<String>>,
    /// Open Preferences at this page.
    pub preferences: Option<prefs::Page>,
    /// The Run widget shows the made-up state this file names (`run_widget::demo`).
    pub run_widget: Option<PathBuf>,
    /// The library's shared controls in every state (`models::demo`): the scene.
    pub library_controls: Option<String>,
    /// Open the Model library at this place: `discover`, a section, `card:<id>`, `installed`, `downloads`, `find:<words>`.
    pub library: Option<String>,
    /// Open the Assets tab: what `AssetsView::preset` reads.
    pub assets: Option<String>,
    /// The library as on a machine with this graphics card: its name and its memory in GiB.
    pub library_card: Option<(String, u64)>,
    /// What the status bar reads as used of 24 GiB of VRAM and 64 GiB of RAM, in percent (without an engine).
    pub memory: Option<u64>,
}

impl AtLaunch {
    pub(crate) fn before_open(
        &mut self,
        shell: &mut Shell,
        window: &mut Window,
        cx: &mut Context<Shell>,
    ) {
        if let Some(page) = self.preferences.take() {
            shell.show_prefs(page, window, cx);
        }
        if self.models_dialog {
            shell.show_panel(crate::panels::PanelKind::Models, window, cx);
        }
        if self.run_on_start {
            shell.run_graph(cx);
        }
    }

    pub(crate) fn after_open(
        &mut self,
        shell: &mut Shell,
        window: &mut Window,
        cx: &mut Context<Shell>,
    ) {
        if let (Some(file), Some(widget)) = (self.run_widget.take(), shell.run_widget.clone()) {
            widget.update(cx, |w, cx| w.follow_scenes(file, window, cx));
        }
        if let Some(scene) = self.library_controls.take() {
            crate::models::demo::show(&scene, shell, window, cx);
        }
        if let Some((name, gib)) = self.library_card.take() {
            crate::models::library::catalog::pretend_card(name, gib << 30);
        }
        if let Some(place) = self.assets.take() {
            shell.preset_assets(&place, window, cx);
        }
        if let Some(place) = self.library.take() {
            shell.preset_library(&place, window, cx);
        }
        if let Some(source) = self.plugins_window.take() {
            shell.preset_plugins(source, window, cx);
        }
        if let Some(percent) = self.memory.take() {
            let of = |gib: u64| graft_engine::memory::MemUse {
                used: (gib << 30) / 100 * percent.min(100),
                total: gib << 30,
            };
            let state = graft_engine::memory::MemoryState {
                vram: Some(of(24)),
                ram: Some(of(64)),
                models: Vec::new(),
                pinned_host_bytes: 0,
                results: Default::default(),
            };
            shell.bridge.update(cx, |b, cx| b.set_memory(state, cx));
        }
        if let Some(path) = self.export_to.take() {
            docops::preset_export_target(path);
            shell.export_workflow(window, cx);
        }
        if let Some(kind) = self.model_picker.take() {
            let (kind, folder) = match kind.strip_prefix("dir:") {
                Some(k) => (k.to_owned(), true),
                None => (kind, false),
            };
            let at = gpui_kit::point(
                theme::px_size(tk::Size::PanelMinWidth),
                theme::px_space(tk::Space::Xxl),
            );
            // "checkpoint@sdxl": for an input that takes one family.
            let (kind, arch) = match kind.split_once('@') {
                Some((kind, arch)) => (kind.to_owned(), vec![arch.to_owned()]),
                None => (kind, Vec::new()),
            };
            let want = crate::models::picker::Want {
                kind,
                archs: arch,
                current: None,
                folder,
            };
            shell.show_model_picker(want, at, None, window, cx);
        }
    }
}

/// The Assistant with recorded answers, and with the program that plays Codex when there is one.
pub(crate) fn assistant(
    engine: std::sync::Arc<graft_core::LocalEngine>,
    answers: graft_assistant::fake::Fake,
    program: Option<std::path::PathBuf>,
) -> graft_assistant::Assistant {
    use graft_assistant::{Assistant, models::Choice, outside};
    let Some(program) = program else {
        return Assistant::scripted(engine, answers);
    };
    let agents = outside::Agents::scripted(engine.config.data_dir.clone(), program, &[]);
    let made = Assistant::scripted_beside(engine, answers, agents);
    made.use_model(Choice::Outside(outside::Agent::Codex));
    made
}
