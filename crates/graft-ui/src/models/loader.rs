//! Turning a model row into a loader node: which node type loads which kind of file, the drag payload
//! and the edit transaction that adds the node with the file already chosen.

use gpui_kit::*;
use graft_graph::loaders::loader_of;
use graft_graph::{EditOp, Input, Scope, SpecSource, Transaction};
use graft_registry::ModelEntry;
use graft_types::{
    ArchCtor, ModelRef, NodeId, NodeSpec, NodeTypeRef, PluginName, PortName, PortSpec, Type,
};
use std::sync::Arc;

use crate::theme::{self, StyledExt};
use graft_tokens as tk;

/// What to add to the graph for one model file.
#[derive(Clone, Debug)]
pub struct LoaderRequest {
    /// `plugin@version/Name`, e.g. the checkpoint loader.
    pub node_type: String,
    /// The model input the file goes into.
    pub input: PortName,
    pub model: ModelRef,
    /// The label shown while dragging and in the undo history.
    pub label: String,
}

/// The loader of a model file, with the input that takes the file: of a network or a text encoder the installed node that
/// says it loads its architecture. `None` for what no loader takes alone (LUTs are read by their own node, detectors by
/// Detect).
pub fn loader_for(entry: &ModelEntry, specs: &dyn SpecSource) -> Option<(String, PortName)> {
    let d = &entry.detected;
    if d.unsupported.is_some() {
        return None;
    }
    let named = |id: &str, input: &str| {
        let plugin = PluginName::new("graft.core");
        let newest = specs.versions(&plugin, id).pop()?;
        Some((
            format!("{plugin}@{}/{id}", newest.version),
            PortName::new(input),
        ))
    };
    match (d.kind.as_str(), d.subtype.as_deref()) {
        ("checkpoint", _) => named("LoadCheckpoint", "ckpt"),
        ("vae", _) => named("LoadVAE", "vae"),
        ("lora", _) => named("LoadLoRA", "lora"),
        ("upscale", _) => named("LoadUpscaleModel", "file"),
        ("text_encoder", Some("clip_l")) => named("LoadFluxTextEncoders", "clip_l"),
        ("text_encoder", Some("t5xxl")) => named("LoadFluxTextEncoders", "t5"),
        _ => loader_of(specs, &d.kind, &|a| entry.fits(a))
            .map(|(plugin, spec, port)| (format!("{plugin}@{}/{}", spec.version, spec.id), port)),
    }
}

/// The model input of a loader node whose file a click chooses (the inverse of [`loader_for`]); `None` for other nodes.
pub fn input_of_loader(spec: &NodeSpec) -> Option<&PortSpec> {
    let loads = |c: ArchCtor| {
        spec.outputs
            .iter()
            .any(|o| o.ty.to_string().starts_with(c.name()))
    };
    let loader = [ArchCtor::Model, ArchCtor::Clip, ArchCtor::Vae]
        .into_iter()
        .any(loads)
        || spec.id == "LoadUpscaleModel";
    let is_file = |p: &&PortSpec| matches!(p.ty.concrete(), Some(Type::ModelFile(_)));
    loader.then(|| spec.inputs.iter().find(is_file)).flatten()
}

impl LoaderRequest {
    pub fn for_entry(entry: &ModelEntry, specs: &dyn SpecSource) -> Option<Self> {
        let (node_type, input) = loader_for(entry, specs)?;
        let model = ModelRef {
            sha256: entry.sha256.clone(),
            name: entry.name.clone(),
            kind: entry.detected.kind.clone(),
            arch: entry.detected.arch.clone(),
            size: Some(entry.size),
            folder: entry.is_folder(),
            sources: Vec::new(),
        };
        Some(Self {
            node_type,
            input,
            model,
            label: format!("Add loader for {}", entry.name),
        })
    }

    /// The transaction that adds the loader at `at` (graph units) in `scope`.
    pub fn transaction(
        &self,
        scope: Scope,
        id: Option<NodeId>,
        at: [f32; 2],
    ) -> Result<Transaction, String> {
        let ty: NodeTypeRef = self.node_type.parse()?;
        let mut inputs = std::collections::BTreeMap::new();
        inputs.insert(self.input.clone(), self.value()?);
        let op = EditOp::AddNode {
            scope,
            id,
            ty,
            inputs,
            pos: Some(at),
            title: None,
            props: Default::default(),
        };
        Ok(Transaction {
            ops: vec![op],
            label: Some(self.label.clone()),
            coalesce: None,
        })
    }

    fn value(&self) -> Result<Input, String> {
        Ok(Input::Const {
            value: serde_json::to_value(&self.model).map_err(|e| e.to_string())?,
        })
    }
}

/// The drag payload of a model row: drop it on the canvas (or a picker) to create the loader.
#[derive(Clone, Debug)]
pub struct ModelDrag(pub Arc<LoaderRequest>);

/// What follows the pointer while a row is dragged.
pub struct DragGhost {
    pub label: String,
    /// Where in the row the pointer took hold: what follows it is drawn from the row's corner.
    pub held: Point<Pixels>,
}

impl Render for DragGhost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let label = div()
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Accent))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Drag)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(self.label.clone());
        // Below the pointer, so that it does not cover what is dropped on.
        let beside = theme::px_space(tk::Space::L);
        div()
            .pl(self.held.x + beside)
            .pt(self.held.y + beside)
            .child(label)
    }
}
