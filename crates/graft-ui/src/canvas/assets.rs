//! Assets in the open workflows: which use one, an Asset node for one, and an open workflow that takes its newer version.
//! What a workflow writes down of an asset is its `assets` table; every change here is one undo step.

use gpui_kit::*;
use graft_graph::{EditOp, GraphDoc, Input, Item, SelectOp, SpecSource as _, Transaction};
use graft_types::asset_names::{free_name, name_key};
use graft_types::{Asset, AssetId, InPortRef, NodeId, NodeTypeRef, OutPortRef, PluginName, PortName};
use std::collections::BTreeMap;

use super::view::CanvasView;
use super::workflows::title_of;

/// An open workflow that uses an asset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetUser {
    pub uid: u64,
    pub title: String,
    /// What the workflow calls the asset.
    pub name: String,
    pub version: u32,
}

/// The name an asset has in `doc`: the one it has there already, its own, or the next free one when the workflow means
/// something else by it.
pub(super) fn name_in(doc: &GraphDoc, asset: &Asset) -> String {
    let known = doc.assets.iter().find(|(_, b)| b.id == asset.id);
    if let Some((name, _)) = known {
        return name.clone();
    }
    let taken = |key: &str| doc.assets.keys().any(|n| name_key(n) == key);
    free_name(&asset.name, taken)
}

pub(super) fn bind(name: &str, asset: &Asset, version: u32) -> EditOp {
    EditOp::BindAsset {
        name: name.to_owned(),
        id: asset.id.clone(),
        version,
        asset: asset.binding(version),
    }
}

/// The edits that give every name of `asset` in `doc` its current version; none when all have it.
fn newer(doc: &GraphDoc, asset: &Asset) -> Option<Transaction> {
    let old = doc.assets.iter();
    let old = old.filter(|(_, b)| b.id == asset.id && b.version != asset.current);
    let ops: Vec<EditOp> = old.map(|(n, _)| bind(n, asset, asset.current)).collect();
    (!ops.is_empty()).then(|| Transaction {
        ops,
        label: Some(format!("Use version {} of @{}", asset.current, asset.name)),
        coalesce: None,
    })
}

impl CanvasView {
    /// The open workflows that use the asset, the one on screen first; one with two names for it stands there twice.
    pub(crate) fn asset_users(&self, id: &AssetId) -> Vec<AssetUser> {
        let all = self.open_uids().filter_map(|uid| Some((uid, self.editor_of(uid)?)));
        all.flat_map(|(uid, editor)| {
            let title = title_of(editor);
            let doc = editor.doc();
            let of = doc.assets.iter().filter(|(_, b)| b.id == *id);
            let of = of.map(|(name, b)| AssetUser {
                uid,
                title: title.clone(),
                name: name.clone(),
                version: b.version,
            });
            of.collect::<Vec<_>>()
        })
        .collect()
    }

    /// Adds an Asset node for `asset` at a window position, or in the middle of the view, and selects it.
    pub(crate) fn use_asset(
        &mut self,
        asset: &Asset,
        at: Option<Point<Pixels>>,
        cx: &mut Context<Self>,
    ) -> Result<NodeId, String> {
        let at = at.map(|at| self.graph_point(at));
        self.add_asset(asset, at, None, cx)
    }

    /// The same at a place of the graph; `wire`: the input its output of that name goes to.
    pub(super) fn add_asset(
        &mut self,
        asset: &Asset,
        at: Option<Point<f32>>,
        wire: Option<(InPortRef, &str)>,
        cx: &mut Context<Self>,
    ) -> Result<NodeId, String> {
        let plugin = PluginName::new("graft.std");
        let newest = self.editor.catalog().versions(&plugin, "Asset").pop();
        let version = newest.ok_or("this Graft has no Asset node")?.version;
        let ty: NodeTypeRef = format!("{plugin}@{version}/Asset").parse()?;
        let mut at = match at {
            Some(at) => at,
            None => {
                // Its middle in the middle, not its corner.
                let half = graft_tokens::size(graft_tokens::Size::NodeCardWidth) / 2.0;
                let middle = self.viewport.center;
                point(middle.x - half, middle.y - half)
            }
        };
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        // Two at the same place would look like one.
        let step = graft_tokens::assets::NODE_STEP;
        let layout = doc.scope_layout(&scope);
        let there = |at: Point<f32>| {
            layout.is_some_and(|l| {
                l.nodes.values().any(|n| {
                    (n.pos[0] - at.x).abs() < 1.0 && (n.pos[1] - at.y).abs() < 1.0
                })
            })
        };
        while there(at) {
            at = point(at.x + step, at.y + step);
        }
        let name = name_in(&doc, asset);
        let id = doc.fresh_node_id(&scope);
        let value = serde_json::Value::String(name.clone());
        let inputs = BTreeMap::from([(PortName::new("asset"), Input::Const { value })]);
        let mut ops = Vec::new();
        // One the workflow knows keeps the version it has there.
        if !doc.assets.contains_key(&name) {
            ops.push(bind(&name, asset, asset.current));
        }
        ops.push(EditOp::AddNode {
            scope: scope.clone(),
            id: Some(id.clone()),
            ty,
            inputs,
            pos: Some([at.x, at.y]),
            title: None,
            props: Default::default(),
        });
        if let Some((to, port)) = wire {
            let from = OutPortRef {
                node: id.clone(),
                port: PortName::new(port),
            };
            ops.push(EditOp::Connect {
                scope: scope.clone(),
                from,
                to,
            });
        }
        let tx = Transaction {
            ops,
            label: Some(format!("Add @{name}")),
            coalesce: None,
        };
        self.transact(tx, cx)
            .ok_or_else(|| format!("@{name} was refused by the workflow"))?;
        self.select(SelectOp::Set(vec![Item::Node(scope, id.clone())]), cx);
        Ok(id)
    }

    /// An Asset node for `asset` left of the node at `target`, wired into its input, in one undo step.
    pub(super) fn wire_asset(&mut self, target: &super::events::InputTarget, asset: &Asset, cx: &mut Context<Self>) {
        let at = {
            let graph = self.shared.graph.borrow();
            let node = graph.find(&target.node).map(|ix| graph.nodes[ix as usize].pos);
            node.map(|p| point(p.x - graft_tokens::size(graft_tokens::Size::NodeCardWidth) - graft_tokens::size(graft_tokens::Size::NodeColumnGap), p.y))
        };
        let to = InPortRef { node: NodeId::new(target.node.as_ref()), port: PortName::new(target.port.as_ref()) };
        if let Err(e) = self.add_asset(asset, at, Some((to, "asset")), cx) {
            crate::assets_tab::after::failed(format!("The asset was not added: {e}"), cx);
        }
    }

    /// A card of the Assets tab was dropped at a window position.
    pub(super) fn drop_asset(
        &mut self,
        id: &AssetId,
        at: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let asset = self.engine.as_ref().and_then(|e| e.asset_library().get(id));
        let added = match &asset {
            Some(asset) => self.use_asset(asset, Some(at), cx).map(|_| ()),
            None => Err("it is not in the library any more".to_owned()),
        };
        if let Err(e) = added {
            crate::assets_tab::after::failed(format!("The asset was not added: {e}"), cx);
        }
    }

    /// The open workflows take the current version of `asset`, each in one undo step. Returns how many did.
    pub(crate) fn update_asset(&mut self, asset: &Asset, cx: &mut Context<Self>) -> usize {
        let mut done = 0;
        for uid in self.open_uids().collect::<Vec<_>>() {
            let Some(tx) = self.doc_of(uid).and_then(|doc| newer(&doc, asset)) else {
                continue;
            };
            let took = match self.parked_editor(uid) {
                Some(editor) => editor.apply(tx).is_ok(),
                None => self.transact(tx, cx).is_some(),
            };
            done += usize::from(took);
        }
        cx.notify();
        done
    }
}
