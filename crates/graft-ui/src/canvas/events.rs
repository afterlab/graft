//! What the canvas asks the rest of the app to do: show the log, open the model picker for a
//! loader input, launch the mask painter. The shell subscribes and answers (a picked model comes
//! back through `CanvasView::apply_model`).

use gpui_kit::*;
use std::path::PathBuf;

/// An input of a node, named so it stays valid while the document changes.
#[derive(Clone, Debug, PartialEq)]
pub struct InputTarget {
    pub node: SharedString,
    pub port: SharedString,
}

/// A model file, as the one who asks for its info knows it: a loader input holds its name.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelName {
    Name(String),
    Path(PathBuf),
}

impl ModelName {
    pub fn is(&self, entry: &graft_registry::ModelEntry) -> bool {
        match self {
            ModelName::Name(name) => entry.name == *name,
            ModelName::Path(path) => entry.path == *path,
        }
    }
}

impl std::fmt::Display for ModelName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelName::Name(name) => f.write_str(name),
            ModelName::Path(path) => write!(f, "{}", path.display()),
        }
    }
}

#[derive(Clone, Debug)]
pub enum CanvasEvent {
    /// A model input was clicked: open the picker for this kind of file at a window position.
    PickModel { target: InputTarget, kind: String, archs: Vec<String>, folder: bool, current: Option<String>, at: Point<Pixels> },
    /// An HTTP request's fields were clicked: the shell opens the rows editor on this text.
    EditFields { target: InputTarget, node: String, text: String },
    /// "Model Info" on a node that holds a model: show it in the Models panel.
    ModelInfo { model: ModelName },
    /// The hover card's "Download": a missing model a plugin declares (plugin name, model id).
    DownloadModel { plugin: String, model: String },
    /// A node card's (or the status line's) "Install plugin": the plugins the open workflow needs (the shell
    /// shows the install prompt, or the Plugins window when the workflow records none).
    InstallPlugins,
    /// A mask input was clicked: open the painter on this image (when the node has one).
    PaintMask { target: InputTarget, image: Option<PathBuf> },
    /// The open workflows, their order, titles or unsaved marks changed (the tab row redraws).
    WorkflowsChanged,
    /// A graph file was opened or saved (the recent list remembers it).
    PathUsed { path: PathBuf, title: String },
    /// A run of the workflow in this file made this picture (its card on the Start page shows it).
    Made { path: PathBuf, picture: PathBuf },
    /// A workflow file or a folder of them was renamed or moved (the recent list follows).
    FilesMoved { from: PathBuf, to: PathBuf },
    /// Closing these workflows was asked for and some have unsaved changes: the shell asks Save / Discard /
    /// Cancel, once for all of them.
    ConfirmClose { uids: Vec<u64> },
    /// A workflow was opened in a tab (the shell checks the plugins it records).
    WorkflowOpened { graph: std::sync::Arc<graft_graph::GraphDoc>, title: String },
    /// A document opened from outside the window (`graft <file>` while the app runs, an agent) got its
    /// tab: the start screen closes so the tab shows.
    DocumentArrived,
    /// Esc reached the canvas and nothing there used it (no gesture, menu, palette or selection): it stops
    /// the runs the Run widget started, like Stop.
    EscapeUnused,
}
