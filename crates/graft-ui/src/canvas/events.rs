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

#[derive(Clone, Debug)]
pub enum CanvasEvent {
    /// An error band's "Show in log".
    ShowLog,
    /// A model input was clicked: open the picker for this kind of file at a window position.
    PickModel { target: InputTarget, kind: String, folder: bool, current: Option<String>, at: Point<Pixels> },
    /// An issue band's "Download": a missing model a plugin declares (plugin name, model id).
    DownloadModel { plugin: String, model: String },
    /// A node card's (or the status line's) "Install plugin": the plugins the open workflow needs (the shell
    /// shows the install prompt, or the Plugins window when the workflow records none).
    InstallPlugins { missing: Option<String> },
    /// A mask input was clicked: open the painter on this image (when the node has one).
    PaintMask { target: InputTarget, image: Option<PathBuf> },
    /// The open workflows, their order, titles or unsaved marks changed (the tab row redraws).
    WorkflowsChanged,
    /// A graph file was opened or saved (the recent list remembers it).
    PathUsed { path: PathBuf, title: String },
    /// Closing a workflow with unsaved changes was asked for: the shell asks Save / Discard / Cancel.
    ConfirmClose { uid: u64 },
    /// A workflow was opened in a tab (the shell checks the plugins it records).
    WorkflowOpened { graph: std::sync::Arc<graft_graph::GraphDoc>, title: String },
}
