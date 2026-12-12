//! Turning a model row into a loader node: which node type loads which kind of file, the drag payload
//! and the edit transaction that adds the node with the file already chosen.

use gpui_kit::*;
use graft_graph::{EditOp, Input, Scope, Transaction};
use graft_registry::ModelEntry;
use graft_types::{ModelRef, NodeId, NodeTypeRef, PortName};
use std::sync::Arc;

use crate::theme::{self, StyledExt};
use graft_tokens as tk;

/// What to add to the graph for one model file.
#[derive(Clone, Debug)]
pub struct LoaderRequest {
    /// `plugin@version/Name`, e.g. the checkpoint loader.
    pub node_type: String,
    /// The model input the file goes into.
    pub input: &'static str,
    pub model: ModelRef,
    /// The label shown while dragging and in the undo history.
    pub label: String,
}

/// The loader for a model kind, with the input that takes the file; `None` for kinds that no loader
/// takes alone (LUTs are read by their own node, detectors by Detect).
pub fn loader_for(entry: &ModelEntry) -> Option<(&'static str, &'static str)> {
    let d = &entry.detected;
    if d.unsupported.is_some() {
        return None;
    }
    match d.kind.as_str() {
        "checkpoint" => Some(("graft.core@1.0/LoadCheckpoint", "ckpt")),
        "vae" => Some(("graft.core@1.0/LoadVAE", "vae")),
        "lora" => Some(("graft.core@1.0/LoadLoRA", "lora")),
        "upscale" => Some(("graft.core@1.0/LoadUpscaleModel", "file")),
        "diffusion_model" => Some(("graft.core@1.0/LoadDiffusionModel", "file")),
        "text_encoder" => match d.subtype.as_deref() {
            Some("clip_l") => Some(("graft.core@1.0/LoadFluxTextEncoders", "clip_l")),
            Some("t5xxl") => Some(("graft.core@1.0/LoadFluxTextEncoders", "t5")),
            _ => None,
        },
        _ => None,
    }
}

/// The model kind a loader node type takes (the inverse of [`loader_for`]); `None` for other nodes.
pub fn kind_of_loader(node_type: &str) -> Option<&'static str> {
    match node_type.rsplit('/').next()? {
        "LoadCheckpoint" => Some("checkpoint"),
        "LoadVAE" => Some("vae"),
        "LoadLoRA" => Some("lora"),
        "LoadUpscaleModel" => Some("upscale"),
        "LoadDiffusionModel" => Some("diffusion_model"),
        "LoadFluxTextEncoders" => Some("text_encoder"),
        _ => None,
    }
}

impl LoaderRequest {
    pub fn for_entry(entry: &ModelEntry) -> Option<Self> {
        let (node_type, input) = loader_for(entry)?;
        let model = ModelRef {
            sha256: entry.sha256.clone(),
            name: entry.name.clone(),
            kind: entry.detected.kind.clone(),
            arch: entry.detected.arch.clone(),
            size: Some(entry.size),
            folder: entry.is_folder(),
            sources: Vec::new(),
        };
        Some(Self { node_type: node_type.to_owned(), input, model, label: format!("Add loader for {}", entry.name) })
    }

    /// The transaction that adds the loader at `at` (graph units) in `scope`.
    pub fn transaction(&self, scope: Scope, id: Option<NodeId>, at: [f32; 2]) -> Result<Transaction, String> {
        let ty: NodeTypeRef = self.node_type.parse()?;
        let mut inputs = std::collections::BTreeMap::new();
        inputs.insert(PortName::new(self.input), self.value()?);
        let op = EditOp::AddNode { scope, id, ty, inputs, pos: Some(at), title: None, props: Default::default() };
        Ok(Transaction { ops: vec![op], label: Some(self.label.clone()), coalesce: None })
    }

    /// The transaction that sets this model on an existing loader node of the same type.
    pub fn set_input(&self, scope: Scope, node: NodeId) -> Result<Transaction, String> {
        let to = graft_types::InPortRef { node, port: PortName::new(self.input) };
        let value = serde_json::to_value(&self.model).map_err(|e| e.to_string())?;
        let op = EditOp::SetInput { scope, to, value };
        Ok(Transaction { ops: vec![op], label: Some(format!("Set model to {}", self.model.name)), coalesce: None })
    }

    fn value(&self) -> Result<Input, String> {
        Ok(Input::Const { value: serde_json::to_value(&self.model).map_err(|e| e.to_string())? })
    }
}

/// The drag payload of a model row: drop it on the canvas (or a picker) to create the loader.
#[derive(Clone, Debug)]
pub struct ModelDrag(pub Arc<LoaderRequest>);

/// What follows the pointer while a row is dragged.
pub struct DragGhost {
    pub label: String,
}

impl Render for DragGhost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Accent))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Drag)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(self.label.clone())
    }
}
