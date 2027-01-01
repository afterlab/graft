//! What a dragged asset or result does where it is let go: a prompt gets the name, a file field the file, a socket a node
//! with a wire, an Asset node another asset, and the empty canvas a node. The same is in the menu of the row.

use std::path::PathBuf;

use gpui_kit::*;
use graft_graph::{EditOp, Input, SpecSource as _};
use graft_tokens::{self as tk, ColorRole, Radius, Space, TypeRole};
use graft_types::{Asset, AssetId, FileKind, InPortRef, NodeId, PluginName, PortName};
#[cfg(test)]
use graft_types::OutPortRef;

use super::assets::{bind, name_in};
use super::controls::Key;
use super::events::InputTarget;
use super::geometry;
use super::hit::Hit;
use super::model::{Side, Socket, WidgetKind};
use super::view::CanvasView;
use crate::assets_tab::{after, from, picker};
use crate::theme::{self, StyledExt};

/// What an input does with an asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Takes {
    /// Its name goes into the text.
    Name,
    /// The path of one of its files.
    File,
    /// The asset itself: an Asset node, or a socket for a whole one.
    Asset,
    /// An Asset node before it, wired from an output for its kind of file.
    Wire,
    /// The same for a list of references: the whole asset, through the node that puts it into the list.
    List,
}

/// Where a drag is: the input it would change.
#[derive(Clone, Debug, PartialEq)]
pub struct Over {
    pub key: Key,
    takes: Takes,
    says: SharedString,
}

impl CanvasView {
    /// The outputs of the Asset node that fit into input `key`, by their names.
    fn fitting(&self, key: Key) -> Vec<&'static str> {
        let graph = self.shared.graph.borrow();
        let ty = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).and_then(|r| r.port.ty.clone());
        let versions = self.editor.catalog().versions(&PluginName::new("graft.std"), "Asset");
        let (Some(ty), Some(asset)) = (ty, versions.last()) else { return Vec::new() };
        let fits = |name: &&str| asset.outputs.iter().any(|o| o.name.as_str() == *name && super::palette::produces(&o.ty, &ty));
        ["picture", "video", "sound", "text"].into_iter().filter(fits).collect()
    }

    /// What input `key` does with an asset; none: nothing.
    pub(super) fn takes(&self, key: Key) -> Option<Takes> {
        let row = self.shared.graph.borrow().nodes.get(key.0 as usize)?.inputs.get(key.1 as usize)?.clone();
        let names = row.names && !row.linked;
        Some(match &row.widget {
            Some(WidgetKind::Asset { .. }) => Takes::Asset,
            Some(WidgetKind::File { .. }) if !row.linked => Takes::File,
            _ if names => Takes::Name,
            _ if row.bare || row.body.is_some() => return None,
            _ if !self.fitting(key).is_empty() => Takes::Wire,
            _ if self.between(socket(key)).is_some() => Takes::List,
            _ => return None,
        })
    }

    /// The input under a window point that something dropped there is for.
    fn input_at(&self, at: Point<Pixels>) -> Option<Key> {
        let canvas = self.shared.bounds.get().filter(|b| b.contains(&at))?;
        let p = self.viewport.to_graph(at, canvas);
        let on = match self.hit_at(at, canvas) {
            Hit::Socket(s) => return (s.side == Side::Input).then_some((s.node, s.index)),
            Hit::Node(ix) | Hit::Widget((ix, _)) => ix,
            _ => return None,
        };
        let row = self.row_under(on, p).filter(|s| s.side == Side::Input).map(|s| (s.node, s.index));
        if let Some(key) = row.filter(|k| self.takes(*k).is_some()) {
            return Some(key);
        }
        // Anywhere on a loader, or on an Asset node, means its one file or asset.
        let graph = self.shared.graph.borrow();
        let inputs = graph.nodes[on as usize].inputs.iter().enumerate();
        let own = |r: &super::model::InputRow| !r.linked && (matches!(r.widget, Some(WidgetKind::File { .. })) || (r.bare && matches!(r.widget, Some(WidgetKind::Asset { .. }))));
        let mut files = inputs.filter(|(_, r)| own(r)).map(|(i, _)| (on, i as u16));
        files.next().filter(|_| files.next().is_none())
    }

    /// An asset is dragged over the canvas: the input it would change is marked.
    pub(super) fn drag_asset(&mut self, name: &str, at: Point<Pixels>, cx: &mut Context<Self>) {
        let over = self.input_at(at).and_then(|key| {
            let takes = self.takes(key)?;
            let says = match takes {
                Takes::Name => format!("Write @{name}"),
                Takes::File => format!("Take the file of @{name}"),
                Takes::Asset => format!("Use @{name}"),
                Takes::Wire | Takes::List => format!("Wire @{name}"),
            };
            Some(Over { key, takes, says: says.into() })
        });
        self.mark_drag(over, cx);
    }

    /// Results are dragged over the canvas.
    pub(super) fn drag_files(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        let over = self.input_at(at).and_then(|key| {
            let takes = self.takes(key)?;
            let says = match takes {
                Takes::Name => "Save as an asset and write its name",
                Takes::File => "Take this file",
                Takes::Asset | Takes::List => "Save as an asset and use it",
                Takes::Wire => "Wire this file",
            };
            Some(Over { key, takes, says: says.into() })
        });
        self.mark_drag(over, cx);
    }

    fn mark_drag(&mut self, over: Option<Over>, cx: &mut Context<Self>) {
        if self.drag_over != over {
            self.drag_over = over;
            cx.notify();
        }
    }

    /// The mark on the input under a drag, with what letting go does.
    pub(super) fn drag_mark(&self, cx: &App) -> Option<AnyElement> {
        let over = self.drag_over.as_ref().filter(|_| cx.has_active_drag())?;
        let canvas = self.shared.bounds.get()?;
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(over.key.0 as usize)?;
        let row = usize::from(over.key.1);
        let shows = !node.inputs.get(row)?.linked && !matches!(over.takes, Takes::Wire | Takes::List) && node.inputs[row].widget.is_some();
        let r = if shows { geometry::control_rect(node, row) } else { geometry::row_rect(node, Side::Input, row)? };
        let from = self.viewport.to_screen(r.origin, canvas) - canvas.origin;
        let zoom = self.viewport.zoom;
        let accent = theme::color(ColorRole::Accent);
        let words = div()
            .absolute()
            .left(px(0.0))
            .bottom_full()
            .mb(theme::px_space(Space::Xs))
            .px(theme::px_space(Space::S))
            .py(theme::px_space(Space::Xs))
            .rounded(theme::px_radius(Radius::Small))
            .bg(accent)
            .whitespace_nowrap()
            .type_role(TypeRole::UiSmallStrong)
            .text_color(theme::color(ColorRole::OnAccent))
            .child(over.says.clone());
        let mark = div()
            .id("drag-mark")
            .debug_selector(|| "drag-mark".into())
            .absolute()
            .left(from.x)
            .top(from.y)
            .w(px(r.size.width * zoom))
            .h(px(r.size.height * zoom))
            .rounded(theme::px_radius(Radius::Small))
            .border_2()
            .border_color(accent)
            .bg(accent.opacity(tk::canvas::run_pill::TARGET_ALPHA))
            .child(words);
        Some(mark.into_any_element())
    }

    /// A card of the Assets tab was dropped at a window position.
    pub(super) fn drop_asset(&mut self, id: &AssetId, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.drag_over = None;
        if let Some(key) = self.input_at(at)
            && let Some(takes) = self.takes(key)
        {
            return self.put_asset(key, takes, id, at, window, cx);
        }
        let added = match self.library_asset(id) {
            Some(asset) => self.use_asset(&asset, Some(at), cx).map(|_| ()),
            None => Err("it is not in the library any more".to_owned()),
        };
        if let Err(e) = added {
            after::failed(format!("The asset was not added: {e}"), cx);
        }
    }

    fn library_asset(&self, id: &AssetId) -> Option<Asset> {
        self.engine.as_ref().and_then(|e| e.asset_library().get(id))
    }

    fn put_asset(&mut self, key: Key, takes: Takes, id: &AssetId, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(target), Some(asset)) = (self.target_of(key), self.library_asset(id)) else {
            return after::failed("It is not in the library any more", cx);
        };
        match takes {
            Takes::Name => self.write_name(&target, &asset, cx),
            Takes::Asset => self.give_asset(&target, id, cx),
            Takes::File => self.take_file(target, id.clone(), at, window, cx),
            Takes::List => self.list_asset(&target, &asset, cx),
            Takes::Wire => {
                let files = asset.now().map(|v| v.files.as_slice()).unwrap_or_default();
                let kind = |output: &str| match output {
                    "picture" => FileKind::Picture,
                    "video" => FileKind::Video,
                    "sound" => FileKind::Sound,
                    _ => FileKind::Text,
                };
                let output = self.fitting(key).into_iter().find(|o| files.iter().any(|f| f.kind == kind(o)));
                match output {
                    Some(output) => self.wire_asset(&target, &asset, output, None, cx),
                    None => after::failed(format!("@{} has nothing that fits this socket.", asset.name), cx),
                }
            }
        }
    }

    /// `asset` at the end of a list of references.
    fn list_asset(&mut self, target: &InputTarget, asset: &Asset, cx: &mut Context<Self>) {
        let between = self.key_of(target).and_then(|key| self.between(socket(key)));
        match between {
            Some(between) => self.wire_asset(target, asset, "asset", Some(&between), cx),
            None => after::failed("This socket takes no asset any more", cx),
        }
    }

    /// Writes the name of `asset` at the end of the text of an input, in one undo step.
    pub(super) fn write_name(&mut self, target: &InputTarget, asset: &Asset, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let to = InPortRef { node: NodeId::new(target.node.as_ref()), port: PortName::new(target.port.as_ref()) };
        let now = match doc.node(&scope, &to.node).and_then(|n| n.inputs.get(&to.port)) {
            Some(Input::Const { value }) => value.as_str().unwrap_or_default().to_owned(),
            _ => String::new(),
        };
        let name = name_in(&doc, asset);
        let gap = if now.is_empty() || now.ends_with(char::is_whitespace) { "" } else { " " };
        let mut ops = Vec::new();
        if !doc.assets.contains_key(&name) {
            ops.push(bind(&name, asset, asset.current));
        }
        ops.push(EditOp::SetInput { scope, to, value: format!("{now}{gap}@{name}").into() });
        self.name_step(format!("Write @{name}"), ops, cx);
    }

    /// Results dropped on an input. False: the canvas does with them what it does anywhere else.
    pub(crate) fn drop_on_input(&mut self, paths: &[PathBuf], at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) -> bool {
        self.drag_over = None;
        let Some(first) = paths.first() else { return false };
        let Some((key, takes)) = self.input_at(at).and_then(|k| Some((k, self.takes(k)?))) else { return false };
        let Some(target) = self.target_of(key) else { return false };
        match takes {
            Takes::File => {
                let value = super::model::Value::Text(first.to_string_lossy().into_owned().into());
                self.commit_value(key, value, false, cx);
            }
            Takes::Wire => return self.wire_file(first, key, cx),
            Takes::Name | Takes::Asset | Takes::List => {
                let (view, paths) = (cx.weak_entity(), paths.to_vec());
                window.defer(cx, move |window, cx| {
                    from::save_then(paths, window, cx, move |id, cx| {
                        view.update(cx, |v, cx| match (takes, v.library_asset(&id)) {
                            (Takes::Name, Some(asset)) => v.write_name(&target, &asset, cx),
                            (Takes::List, Some(asset)) => v.list_asset(&target, &asset, cx),
                            _ => v.give_asset(&target, &id, cx),
                        })
                        .ok();
                    });
                });
            }
        }
        true
    }

    /// "Insert Asset…" and "From Assets…" of a row: an asset is chosen, and does what dropping it there does.
    pub(super) fn asset_for(&mut self, key: Key, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(target), Some(takes)) = (self.target_of(key), self.takes(key)) else { return };
        let holds = match (takes, self.fitting(key).first()) {
            (Takes::Wire, Some(&"picture")) => Some(FileKind::Picture),
            (Takes::Wire, Some(&"video")) => Some(FileKind::Video),
            (Takes::Wire, Some(&"sound")) => Some(FileKind::Sound),
            (Takes::Wire, _) => Some(FileKind::Text),
            _ => None,
        };
        let (view, at) = (cx.weak_entity(), window.mouse_position());
        window.defer(cx, move |window, cx| {
            picker::choose("Choose an asset", holds, window, cx, move |id, window, cx| {
                view.update(cx, |v, cx| {
                    if let Some(key) = v.key_of(&target) {
                        v.put_asset(key, takes, &id, at, window, cx);
                    }
                })
                .ok();
            });
        });
    }
}

fn socket((node, index): Key) -> Socket {
    Socket { node, side: Side::Input, index }
}

#[cfg(test)]
impl CanvasView {
    pub(crate) fn card_bounds(&self) -> Vec<(String, Bounds<f32>)> {
        self.shared.graph.borrow().nodes.iter().map(|n| (n.id.to_string(), geometry::node_bounds(n))).collect()
    }

    /// Lets go of a wire from an output over an input.
    pub(crate) fn wire_for_test(&mut self, from: (&str, &str), to: (&str, &str), cx: &mut Context<Self>) -> bool {
        let (a, b) = {
            let graph = self.shared.graph.borrow();
            let node = graph.find(from.0).expect("the node");
            let index = graph.nodes[node as usize].outputs.iter().position(|o| o.name.as_ref() == from.1).expect("the output");
            (Socket { node, side: Side::Output, index: index as u16 }, socket(self.text_key(to.0, to.1)))
        };
        let Some(between) = self.between_wired(a, b) else { return false };
        let out = OutPortRef { node: NodeId::new(from.0), port: PortName::new(from.1) };
        let to = InPortRef { node: NodeId::new(to.0), port: PortName::new(to.1) };
        self.wire_between(&between, out, &to, None, cx);
        true
    }

    /// The middle of the control of an input, or its socket, in the window.
    pub(crate) fn point_of(&self, node: &str, port: &str, socket: bool) -> Point<Pixels> {
        let graph = self.shared.graph.borrow();
        let node = &graph.nodes[graph.find(node).expect("the node") as usize];
        let row = node.inputs.iter().position(|r| r.port.name.as_ref() == port).expect("the input");
        let at = if socket { geometry::socket_anchor(node, Side::Input, row) } else { geometry::control_rect(node, row).center() };
        self.viewport.to_screen(at, self.shared.bounds.get().expect("drawn"))
    }

    pub(crate) fn drop_for_test(&mut self, id: &AssetId, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.drop_asset(id, at, window, cx);
    }

    pub(crate) fn menu_of_input(&self, node: &str, port: &str) -> Vec<String> {
        let key = self.text_key(node, port);
        self.asset_rows(Some(super::model::Socket { node: key.0, side: Side::Input, index: key.1 })).iter().map(|c| c.label()).collect()
    }
}
