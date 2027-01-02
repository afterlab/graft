//! The session's document as the canvas view-model: one scope's nodes (ports and widgets from the
//! instance spec, socket colours from the bound types), links as wires with their reroute routes,
//! reroutes and frames, in graph units from the scope layout. A subgraph scope also gets two fixed
//! pseudo-nodes for its interface (`$in` feeds the body, `$out` shows what the call returns).
//! Nodes without a layout entry are placed in a column right of the laid-out ones.

use gpui_kit::*;
use graft_graph::{Diagnostic, GraphDoc, Input, Node, NodeMode, Parts, Scope, ScopeLayout, Severity};
use graft_tokens::{self as tk, Size, SocketRole, SocketShape};
use graft_types::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use super::controls::pin;
use super::geometry;
use super::model::{CanvasGraph, CanvasNode, FileKind, Frame, InputRow, Issue, IssueKind, Locate, MediaSpec, PortSpec as Port, Reroute, RowEdit, Value, WidgetKind, Wire};
use super::rows;
use super::values;
use crate::editor::Editor;

/// Id of the pseudo-node whose outputs are a subgraph's inputs (the `$in:<name>` link source).
pub const INPUTS_ID: &str = "$in";
/// Id of the pseudo-node whose inputs show a subgraph's outputs.
pub const OUTPUTS_ID: &str = "$out";

/// The port name of the "+" row on those two cards (no socket can be called that).
pub const ADD_SOCKET: &str = "+";

/// Pseudo-nodes are drawn and wired but never selected, moved or deleted.
pub fn is_fixed(id: &str) -> bool {
    id.starts_with('$')
}

fn port(name: &PortName, label: Option<&str>, expr: &TypeExpr, ty: Option<Type>, optional: bool) -> Port {
    let (role, shape) = ty.as_ref().map_or_else(|| tk::socket_for_expr(expr), tk::socket_for);
    Port { name: name.to_string().into(), label: crate::display::port(name.as_str(), label).into(), role, shape, optional, ty, edit: RowEdit::None }
}

fn lookup(list: &[(PortName, Option<Type>)], name: &PortName) -> Option<Type> {
    list.iter().find(|(n, _)| n == name).and_then(|(_, t)| t.clone())
}

/// The rows a node shows for one spec port: its name with the label, whether it may stay empty, whether it is
/// past what the node always shows, and what the row offers. A list input has one per part, then the "+" row while another part fits.
fn port_rows(spec_port: &graft_types::PortSpec, node: &Node) -> Vec<(PortName, Option<String>, bool, bool, RowEdit)> {
    let Some(parts) = Parts::of(node, spec_port) else {
        return vec![(spec_port.name.clone(), spec_port.label.clone(), spec_port.optional, false, RowEdit::None)];
    };
    let least = spec_port.variadic.map_or(0, |v| v.min);
    let removable = parts.removable();
    let mut rows: Vec<_> = parts.shown().into_iter().map(|i| (parts.port(i), Some(parts.label(i)), spec_port.optional || i >= least, i >= parts.floor(), RowEdit::Part { removable })).collect();
    rows.extend(parts.next().map(|i| (parts.port(i), Some(parts.label(i)), true, true, RowEdit::Add(format!("Add {}", parts.noun()).into()))));
    rows
}

fn constant<'a>(node: &'a Node, name: &PortName) -> Option<&'a serde_json::Value> {
    match node.inputs.get(name) {
        Some(Input::Const { value }) if !value.is_null() => Some(value),
        _ => None,
    }
}

/// One document node as a canvas node (position filled in later).
fn node_view(editor: &Editor, doc: &GraphDoc, scope: &Scope, id: &NodeId, node: &Node, used_outputs: &[PortName], locked: bool, linked: &HashSet<(NodeId, PortName)>) -> CanvasNode {
    let spec = editor.instance_spec(doc, node);
    let generic = spec.as_ref().is_none_or(|s| {
        s.ports_from.is_some() || s.inputs.iter().any(|p| p.ty.concrete().is_none()) || s.outputs.iter().any(|p| p.ty.concrete().is_none())
    });
    let resolved = if generic { editor.with(|s| s.port_types(scope, id)) } else { Default::default() };
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    match &spec {
        Some(spec) => {
            inputs.extend(body_rows(spec, node, doc));
            for p in &spec.inputs {
                // A repeat-rows widget keeps its `files` input in step itself (Z2): it has no row of its own.
                if spec.inputs.iter().any(|q| matches!(&q.widget, Some(WidgetHint::RepeatRows { files: Some(f), .. }) if f == &p.name)) {
                    continue;
                }
                for (name, label, optional, grown, edit) in port_rows(p, node) {
                    let ty = lookup(&resolved.inputs, &name).or_else(|| lookup(&resolved.inputs, &p.name)).or_else(|| p.ty.concrete().cloned());
                    let json = constant(node, &name).or(p.default.as_ref());
                    let adds = matches!(edit, RowEdit::Add(_));
                    let mut widget = values::widget_for(p, ty.as_ref()).filter(|_| !adds);
                    widget = widget.or_else(|| super::asset_node::socket_widget(ty.as_ref()));
                    // What a model picker lists, which may follow another input (a text encoder's family).
                    if let Some(WidgetKind::Model { archs, .. }) = widget.as_mut() {
                        *archs = graft_graph::model_archs(spec, node, p).iter().map(|a| SharedString::from(a.to_string())).collect();
                    }
                    // A size preset offers the sizes the node's family is made for.
                    if matches!(widget, Some(WidgetKind::Select { .. }))
                        && let Some(sizes) = graft_graph::size::offered_sizes(spec, p, &**editor.catalog(), |q| constant(node, &q.name).or(q.default.as_ref()))
                    {
                        widget = Some(values::choices(&sizes));
                    }
                    let empty = matches!(edit, RowEdit::Part { .. }) && json.is_none();
                    let value = match &widget {
                        // A blank field, not a 0 the node does not have.
                        Some(WidgetKind::Number { .. } | WidgetKind::Seed) if empty => Value::Text("".into()),
                        Some(k) => pin(k, values::value_of(k, json)),
                        None => Value::Int(0),
                    };
                    let mut row = InputRow::new(Port { edit, ..port(&name, label.as_deref(), &p.ty, ty, optional) }, widget, value);
                    row.empty = empty;
                    row.grown = grown;
                    row.advanced = p.advanced;
                    row.linked = linked.contains(&(id.clone(), name.clone()));
                    row.names = takes_names(&row, node);
                    row.badge = model_badge(&row.widget, json);
                    row.seed_mode = values::seed_mode_of(json);
                    row.changed = !row.linked && widget_changed(row.widget.as_ref(), constant(node, &name), p.default.as_ref());
                    inputs.push(row);
                }
            }
            for o in &spec.outputs {
                let ty = lookup(&resolved.outputs, &o.name).or_else(|| o.ty.concrete().cloned());
                outputs.push(port(&o.name, o.label.as_deref(), &o.ty, ty, false));
            }
        }
        None => {
            // A type that is not installed: its linked inputs and used outputs, untyped.
            let unknown = TypeExpr::Var(VarName::new("T"));
            for name in node.inputs.keys() {
                inputs.push(InputRow::new(port(name, None, &unknown, None, false), None, Value::Int(0)));
            }
            outputs.extend(used_outputs.iter().map(|n| port(n, None, &unknown, None, false)));
        }
    }
    let media = spec.as_ref().and_then(|s| media_spec(s, &inputs));
    let title = node.title.clone().or_else(|| spec.as_ref().map(|s| crate::display::title(&s.title))).unwrap_or_else(|| node.ty.to_string());
    let call = match &node.ty {
        NodeTypeRef::Subgraph(sg) => Some(sg.to_string().into()),
        NodeTypeRef::Plugin { .. } => None,
    };
    let mut view = CanvasNode {
        id: id.to_string().into(),
        title: title.into(),
        call,
        dimmed: node.mode == NodeMode::Muted,
        bypassed: node.mode == NodeMode::Bypass,
        locked,
        width: tk::size(Size::NodeCardWidth),
        outputs,
        inputs,
        category: spec.as_ref().map(|s| crate::display::category_of(s)).unwrap_or_default().into(),
        summary: spec.as_ref().map(|s| crate::display::prose(&s.description, &port_ids(s))).unwrap_or_default().into(),
        media,
        ..CanvasNode::default()
    };
    if graft_graph::assets::is_asset_node(&node.ty) {
        let path = editor.path();
        super::asset_node::shape(&mut view, node, &editor.with(|s| s.to_show()), used_outputs, path.as_deref().and_then(std::path::Path::parent));
    }
    view
}

/// A flow node's body props (If `then` and `else`, the `body` of Map, Loop and Retry) as selects of the
/// document's subgraphs, first on the card; "None" leaves the prop unset.
fn body_rows(spec: &NodeSpec, node: &Node, doc: &GraphDoc) -> Vec<InputRow> {
    let Some(PortsFrom::Subgraph { props }) = &spec.ports_from else { return Vec::new() };
    let ids: Rc<[SharedString]> = std::iter::once(SharedString::default()).chain(doc.subgraphs.keys().map(|id| id.to_string().into())).collect();
    let titles: Rc<[SharedString]> = std::iter::once("None".into()).chain(doc.subgraphs.iter().map(|(id, sg)| if sg.title.is_empty() { id.to_string().into() } else { sg.title.clone().into() })).collect();
    props
        .iter()
        .map(|prop| {
            let chosen = node.props.get(prop).and_then(serde_json::Value::as_str).and_then(|s| ids.iter().position(|id| id.as_ref() == s)).unwrap_or(0);
            let label = crate::display::port(prop, None);
            let port = Port { name: prop.clone().into(), label: label.into(), role: SocketRole::Opaque, shape: SocketShape::Circle, optional: false, ty: None, edit: RowEdit::None };
            let mut row = InputRow::new(port, Some(WidgetKind::Select { options: titles.clone() }), Value::Choice(chosen));
            row.body = Some(ids.clone());
            row
        })
        .collect()
}

/// What the node's media slot shows: a compare view (`view: compare`), the files of an output node,
/// or the file of its first unlinked `video` / `audio` / `text_file` input; `None` for other nodes.
fn media_spec(spec: &NodeSpec, inputs: &[InputRow]) -> Option<MediaSpec> {
    let row_of = |name: &str| inputs.iter().position(|r| r.port.name.as_ref() == name);
    if let Some(NodeView::AudioRange { source, start, end }) = &spec.view
        && let (Some(start), Some(end)) = (row_of(start.as_str()), row_of(end.as_str()))
    {
        return Some(MediaSpec::AudioRange { source: source.to_string().into(), start, end });
    }
    if let Some(NodeView::Stems { sources }) = &spec.view {
        return Some(MediaSpec::Stems { sources: sources.iter().map(|p| p.to_string().into()).collect() });
    }
    if let Some(NodeView::Compare { a, b, media, mode_input }) = &spec.view {
        let mode = mode_input.as_ref().and_then(|m| inputs.iter().find(|r| r.port.name.as_ref() == m.as_str())).map(|r| r.value.display(r.widget.as_ref()));
        return Some(MediaSpec::Compare {
            a: a.to_string().into(),
            b: b.to_string().into(),
            video: *media == CompareMedia::Video,
            audio: *media == CompareMedia::Audio,
            mode_input: mode_input.as_ref().map(|m| m.to_string().into()),
            mode,
        });
    }
    if spec.output_node {
        return Some(MediaSpec::Output);
    }
    inputs.iter().enumerate().find_map(|(i, r)| match &r.widget {
        Some(WidgetKind::File { kind: kind @ (FileKind::Video | FileKind::Audio | FileKind::Text | FileKind::Image | FileKind::Svg | FileKind::Material), extensions }) if !r.linked => {
            // A `time_range` hint naming this audio input ties its start and end inputs to the waveform.
            let range = spec.inputs.iter().find_map(|p| match &p.widget {
                Some(WidgetHint::TimeRange { audio_port, start, end }) if audio_port.as_str() == r.port.name.as_ref() => {
                    Some((row_of(start.as_str())?, row_of(end.as_str())?))
                }
                _ => None,
            });
            Some(MediaSpec::Loader { input: i, kind: *kind, extensions: extensions.clone(), range: range.filter(|_| *kind == FileKind::Audio) })
        }
        _ => None,
    })
}

/// Whether "@mira" in the text of a row means an asset: a prompt, a text of several lines, and every text of a subgraph's
/// call, which may go to a prompt inside. A score or the words of a song are none.
fn takes_names(row: &InputRow, node: &Node) -> bool {
    let call = matches!(node.ty, NodeTypeRef::Subgraph(_));
    match row.widget {
        Some(WidgetKind::Prompt | WidgetKind::Text { multiline: true }) => super::controls::rich::completes(&row.port.name),
        Some(WidgetKind::Text { .. }) => call,
        _ => false,
    }
}

/// A stored constant that reads differently from the manifest default (no constant: unchanged).
fn widget_changed(widget: Option<&WidgetKind>, stored: Option<&serde_json::Value>, default: Option<&serde_json::Value>) -> bool {
    let (Some(kind), Some(stored)) = (widget, stored) else { return false };
    values::value_of(kind, Some(stored)) != values::value_of(kind, default)
}

/// The architecture of a model reference constant, as the small note beside its trigger.
fn model_badge(widget: &Option<WidgetKind>, json: Option<&serde_json::Value>) -> Option<SharedString> {
    if !matches!(widget, Some(WidgetKind::Model { .. })) {
        return None;
    }
    let arch = json?.get("arch")?.as_str()?;
    Some(crate::models::arch_label(arch).into())
}

/// Gives a node its issues, and its rows the marks that go with them.
pub fn show_issues(view: &mut CanvasNode, issues: Vec<Issue>) {
    view.issues = issues;
    for row in &mut view.inputs {
        row.missing = view.issues.iter().any(|i| i.kind == IssueKind::Missing && i.port.as_ref() == Some(&row.port.name));
        let absent = view.issues.iter().find(|i| i.kind == IssueKind::Unavailable && i.port.as_ref() == Some(&row.port.name));
        row.unavailable = absent.is_some();
        row.needs = absent.and_then(|i| needs(&i.message));
        // A file of another family: the card names the node that loads it and puts it there.
        let model = matches!(row.widget, Some(WidgetKind::Model { .. }));
        if model && view.issues.iter().any(|i| i.kind == IssueKind::Validation && i.fix.is_some() && i.port.as_ref() == Some(&row.port.name)) {
            row.badge = Some("wrong loader".into());
        }
    }
}

/// Marks the model inputs whose files are on their way (`coming`), so that no card asks for what is being downloaded.
pub fn show_coming(graph: &mut CanvasGraph, coming: bool) {
    for node in &mut graph.nodes {
        let of = |i: &Issue, row: &InputRow| i.kind == IssueKind::Unavailable && i.download.is_some() && i.port.as_ref() == Some(&row.port.name);
        for row in &mut node.inputs {
            row.coming = coming && node.issues.iter().any(|i| of(i, row));
        }
    }
}

/// Shows the words an input has now, as [`project`] would. False when its row is not one that only shows a text.
pub fn show_words(editor: &Editor, graph: &mut CanvasGraph, to: &InPortRef) -> bool {
    let doc = editor.doc();
    let Some(node) = doc.node(editor.scope(), &to.node) else { return false };
    let Some(spec) = editor.instance_spec(&doc, node) else { return false };
    let port = spec.inputs.iter().find(|p| p.name == to.port && p.variadic.is_none());
    let (Some(port), Some(ix)) = (port, graph.find(to.node.as_str())) else { return false };
    let row = graph.nodes[ix as usize].inputs.iter_mut().find(|r| r.port.name.as_ref() == to.port.as_str());
    let Some(row) = row.filter(|r| !r.linked && matches!(r.widget, Some(WidgetKind::Prompt | WidgetKind::Text { .. }))) else { return false };
    let Some(kind) = row.widget.clone() else { return false };
    let stored = constant(node, &to.port);
    row.value = pin(&kind, values::value_of(&kind, stored.or(port.default.as_ref())));
    row.changed = widget_changed(Some(&kind), stored, port.default.as_ref());
    true
}

/// The issues of a scope: validation diagnostics that name a node, grouped by node. A required input
/// with no value or link is a `Missing` issue (a socket ring, never a band) and reads plainly
/// ("Latent is not connected").
pub fn issues_by_node(editor: &Editor, scope: &Scope) -> HashMap<String, Vec<Issue>> {
    issues_of(editor, scope, editor.with(|s| s.validate()).0)
}

/// These diagnostics as the issues of their nodes.
pub fn issues_of(editor: &Editor, scope: &Scope, found: Vec<Diagnostic>) -> HashMap<String, Vec<Issue>> {
    let mut by_node: HashMap<String, Vec<Issue>> = HashMap::new();
    let doc = editor.doc();
    let ports_of = |id: &NodeId| -> Vec<(String, Option<String>)> {
        let node = doc.scope_nodes(scope).and_then(|nodes| nodes.get(id));
        let spec = node.and_then(|n| editor.instance_spec(&doc, n));
        spec.map(|s| port_ids(&s)).unwrap_or_default()
    };
    for d in found.into_iter().filter(|d| d.scope == *scope && d.severity != Severity::Info) {
        let install = d.code == "node.unknown" && !of_graft(&doc, &d);
        let Diagnostic { severity, code, message, node, port, fix, download, .. } = d;
        let Some(node) = node else { continue };
        let mut ports = ports_of(&node);
        // An output that is not there: the message names the setting of the other node too.
        if let Some(graft_graph::EditOp::SetInput { to, .. }) = fix.iter().filter(|_| code == "output.hidden").flat_map(|f| &f.ops).next() {
            let node = doc.scope_nodes(scope).and_then(|nodes| nodes.get(&to.node));
            ports.extend(node.and_then(|n| editor.catalog().resolve(&n.ty)).map(|s| port_ids(&s)).unwrap_or_default());
        }
        let kind = match code.as_str() {
            // A link from an output its node does not have now leaves the input without a source, as one never linked.
            MISSING_CODE | "output.hidden" => IssueKind::Missing,
            "model.missing" | "node.unknown" => IssueKind::Unavailable,
            _ => IssueKind::Validation,
        };
        let plain = (code == MISSING_CODE).then(|| port.as_ref().and_then(|p| missing_message(editor, &doc, scope, &node, p.as_str()))).flatten();
        // A flow node whose body is not chosen yet: its body select says what to do.
        let (plain, port) = match unset_body(&message) {
            Some(prop) => (Some(format!("Choose a subgraph for {}", crate::display::port(prop, None))), Some(PortName::new(prop))),
            None => (plain, port),
        };
        let model = (code == "model.missing").then(|| crate::display::missing_model(&message));
        let message = plain.or(model).unwrap_or_else(|| crate::display::message(&message, &ports, &|w| node_title(editor, &doc, scope, w)));
        let fix = fix.map(|tx| (SharedString::from(tx.label.as_deref().map_or_else(|| "Fix".into(), |l| crate::display::message(l, &ports, &|_| None))), Rc::new(tx)));
        by_node.entry(node.to_string()).or_default().push(Issue { error: severity == Severity::Error, message: message.into(), port: port.map(|p| p.to_string().into()), fix, kind, locate: (code == "model.missing").then_some(Locate::Model), download: download.map(|d| (d.plugin.into(), d.model.into())), install });
    }
    for list in by_node.values_mut() {
        list.sort_by_key(|i| !i.error);
    }
    by_node
}

/// Whether a diagnostic is about a node that is part of Graft.
pub fn of_graft(doc: &graft_graph::GraphDoc, d: &Diagnostic) -> bool {
    let node = d.node.as_ref().and_then(|id| doc.scope_nodes(&d.scope)?.get(id));
    matches!(node.map(|n| &n.ty), Some(graft_types::NodeTypeRef::Plugin { plugin, .. }) if doc.requires.part_of_graft(plugin.as_str()))
}

/// What the field of an open model slot says: "needs Qwen3-VL-8B text encoder" of the message
/// "needs Qwen3-VL-8B text encoder: no installed text_encoder file fits".
fn needs(message: &str) -> Option<SharedString> {
    let (what, _) = message.split_once(": no installed ")?;
    what.starts_with("needs ").then(|| what.to_owned().into())
}

/// Every port of a node type with its manifest label (the display helpers turn ids into labels with it).
pub fn port_ids(spec: &NodeSpec) -> Vec<(String, Option<String>)> {
    spec.inputs.iter().map(|p| (p.name.to_string(), p.label.clone())).chain(spec.outputs.iter().map(|p| (p.name.to_string(), p.label.clone()))).collect()
}

/// The title the canvas shows for node `id` of a scope, so messages name nodes by title (looked up per
/// word of a message, never for every node).
pub fn node_title(editor: &Editor, doc: &GraphDoc, scope: &Scope, id: &str) -> Option<String> {
    let n = doc.scope_nodes(scope)?.get(&NodeId::new(id))?;
    Some(n.title.clone().or_else(|| editor.instance_spec(doc, n).map(|s| crate::display::title(&s.title))).unwrap_or_else(|| id.to_owned()))
}

/// The prop a "needs a subgraph in its `then` prop" diagnostic names.
fn unset_body(message: &str) -> Option<&str> {
    message.split_once("needs a subgraph in its `")?.1.strip_suffix("` prop")
}

/// The diagnostic code of a required input with no value or link.
pub const MISSING_CODE: &str = "input.required";

/// "Latent is not connected" for a socket input, "Seed needs a value" for a widget input left empty.
pub fn missing_message(editor: &Editor, doc: &GraphDoc, scope: &Scope, node: &NodeId, port: &str) -> Option<String> {
    let n = doc.scope_nodes(scope)?.get(node)?;
    let spec = editor.instance_spec(doc, n)?;
    let p = spec.inputs.iter().find(|p| p.name.as_str() == PortName::new(port).base())?;
    if let Some(parts) = Parts::of(n, p) {
        let title = node_title(editor, doc, scope, node.as_str())?;
        return parts.missing(&title).map(|(_, why)| why);
    }
    let label = crate::display::port(p.name.as_str(), p.label.as_deref());
    let valued = p.widget.is_some() || p.ty.concrete().is_some_and(|t| WidgetHint::default_for(t, false).is_some());
    Some(if valued { format!("{label} needs a value") } else { format!("{label} is not connected") })
}

/// The interface pseudo-nodes of a subgraph scope.
fn interface_nodes(doc: &GraphDoc, scope: &Scope) -> Vec<CanvasNode> {
    let Scope::Subgraph(sid) = scope else { return Vec::new() };
    let Some(sg) = doc.subgraphs.get(sid) else { return Vec::new() };
    let pseudo = |id: &str, title: &str, outputs: Vec<Port>, inputs: Vec<InputRow>| {
        let mut node = CanvasNode { id: id.into(), title: title.to_owned().into(), width: tk::size(Size::NodeCardWidth), outputs, inputs, ..CanvasNode::default() };
        rows::relayout(&mut node);
        node
    };
    let socket = |name: &PortName, label: Option<&str>, ty: &TypeExpr| Port { edit: RowEdit::Socket, ..port(name, label, ty, ty.concrete().cloned(), false) };
    let adds = |text: &'static str| Port { edit: RowEdit::Add(text.into()), ..port(&PortName::new(ADD_SOCKET), Some(text), &TypeExpr::Var(VarName::new("T")), None, true) };
    let ins = sg.inputs.iter().map(|i| socket(&i.name, i.label.as_deref(), &i.ty)).chain([adds("Add input")]).collect();
    let outs = sg.outputs.iter().map(|o| socket(&o.name, o.label.as_deref(), &o.ty)).chain([adds("Add output")]).map(|p| InputRow::new(p, None, Value::Int(0))).collect();
    vec![pseudo(INPUTS_ID, "Subgraph inputs", ins, Vec::new()), pseudo(OUTPUTS_ID, "Subgraph outputs", Vec::new(), outs)]
}

/// Positions, widths, collapse and colour: the layout's, then a column right of the laid-out nodes
/// for the rest; interface pseudo-nodes sit left and right of the scope's content.
fn place(nodes: &mut [CanvasNode], layout: &ScopeLayout) {
    let gap = (tk::size(Size::NodeColumnGap), tk::size(Size::NodeRowGap));
    let mut laid: Option<Bounds<f32>> = None;
    let mut loose = Vec::new();
    for (i, n) in nodes.iter_mut().enumerate() {
        match layout.nodes.get(&NodeId::new(n.id.as_ref())) {
            Some(l) if !is_fixed(&n.id) => {
                n.pos = point(l.pos[0], l.pos[1]);
                n.width = l.width.unwrap_or(n.width);
                n.height = l.height.filter(|_| rows::resizes_height(n));
                n.collapsed = l.collapsed;
                n.label = l.color.as_ref().and_then(label_index);
                rows::relayout(n);
                let b = geometry::node_bounds(n);
                laid = Some(laid.map_or(b, |acc| acc.union(&b)));
            }
            _ if is_fixed(&n.id) => {}
            _ => loose.push(i),
        }
    }
    let (mut x, mut y) = laid.map_or((0.0, 0.0), |b| (b.right() + gap.0, b.origin.y));
    let top = y;
    for i in loose {
        nodes[i].pos = point(x, y);
        let b = geometry::node_bounds(&nodes[i]);
        laid = Some(laid.map_or(b, |acc| acc.union(&b)));
        y += geometry::node_height(&nodes[i]) + gap.1;
        if y > top + tk::canvas::LAYOUT_COLUMN_SPAN {
            (x, y) = (x + nodes[i].width + gap.0, top);
        }
    }
    let content = laid.unwrap_or_default();
    for n in nodes.iter_mut().filter(|n| is_fixed(&n.id)) {
        n.pos = if n.id.as_ref() == INPUTS_ID {
            point(content.origin.x - n.width - gap.0, content.origin.y)
        } else {
            point(content.right() + gap.0, content.origin.y)
        };
    }
}

/// The label colour 1..=8 a colour token names (`label3` → 3); other tokens name none.
pub fn label_index(color: &TokenName) -> Option<u8> {
    color.as_str().strip_prefix("label")?.parse().ok().filter(|n| (1..=8).contains(n))
}

/// The current scope of the editor's document as the canvas view-model. Nodes are in paint order: the
/// `raised` ones (added most recently, newest last) above the rest.
pub fn project(editor: &Editor, folds: &HashSet<String>, issues: &HashMap<String, Vec<Issue>>, raised: &[SharedString]) -> CanvasGraph {
    let doc = editor.doc();
    let scope = editor.scope().clone();
    let Some(doc_nodes) = doc.scope_nodes(&scope) else { return CanvasGraph::default() };
    let empty = ScopeLayout::default();
    let layout = doc.scope_layout(&scope).unwrap_or(&empty);
    let links: Vec<(InPortRef, OutPortRef)> = doc.links(&scope).map(|(to, from)| (to, from.clone())).collect();
    let mut used: HashMap<&NodeId, Vec<PortName>> = HashMap::new();
    for (_, from) in &links {
        let list = used.entry(&from.node).or_default();
        if !list.contains(&from.port) {
            list.push(from.port.clone());
        }
    }
    let locked = editor.locked_nodes(&scope);
    let linked: HashSet<(NodeId, PortName)> = links.iter().map(|(to, _)| (to.node.clone(), to.port.clone())).collect();
    // A bypassed or muted frame shows its nodes as bypassed or muted (Z1).
    let framed = layout.frame_modes();
    let mut nodes: Vec<CanvasNode> = doc_nodes
        .iter()
        .map(|(id, n)| {
            let mut view = node_view(editor, &doc, &scope, id, n, used.get(id).map_or(&[][..], Vec::as_slice), locked.contains(id), &linked);
            if let Some(&mode) = framed.get(id) {
                (view.dimmed, view.bypassed) = (mode == NodeMode::Muted, mode == NodeMode::Bypass);
            }
            super::wires::named_view(&mut view, n, doc_nodes, editor, &scope);
            show_issues(&mut view, issues.get(id.as_str()).cloned().unwrap_or_default());
            view.dimmed |= view.unavailable();
            view.fold_open = folds.contains(id.as_str());
            rows::relayout(&mut view);
            view
        })
        .collect();
    nodes.extend(interface_nodes(&doc, &scope));
    place(&mut nodes, layout);
    nodes.sort_by_key(|n| raised.iter().position(|r| *r == n.id).map_or(0, |p| p + 1));
    let index: HashMap<String, u32> = nodes.iter().enumerate().map(|(i, n)| (n.id.to_string(), i as u32)).collect();
    let reroute_ids: Vec<&RerouteId> = layout.reroutes.keys().collect();
    let output_ix = |node: u32, port: &str| nodes[node as usize].outputs.iter().position(|p| p.name.as_ref() == port).map(|o| o as u16);
    let input_ix = |node: u32, port: &str| nodes[node as usize].inputs.iter().position(|r| r.port.name.as_ref() == port).map(|i| i as u16);
    let mut wires = Vec::new();
    let mut ends: Vec<(OutPortRef, u32, u16)> = links.iter().filter_map(|(to, from)| Some((from.clone(), index.get(to.node.as_str()).copied()?, input_ix(*index.get(to.node.as_str())?, to.port.as_str())?))).collect();
    if let Scope::Subgraph(sid) = &scope
        && let (Some(sg), Some(&out)) = (doc.subgraphs.get(sid), index.get(OUTPUTS_ID))
    {
        ends.extend(sg.outputs.iter().enumerate().filter_map(|(i, o)| Some((o.from.clone()?, out, i as u16))));
    }
    for (from, to, input) in ends {
        let Some(&src) = index.get(from.node.as_str()) else { continue };
        let Some(out) = output_ix(src, from.port.as_str()) else { continue };
        let key = format!("{}:{}", nodes[to as usize].id, nodes[to as usize].inputs[input as usize].port.name);
        let route = layout.routes.get(&key).into_iter().flatten().filter_map(|r| reroute_ids.iter().position(|x| *x == r).map(|i| i as u32)).collect();
        let role = nodes[src as usize].outputs[out as usize].role;
        wires.push(Wire { from: (src, out), to: (to, input), role, route });
    }
    let mut roles: BTreeMap<u32, SocketRole> = BTreeMap::new();
    for w in &wires {
        for r in &w.route {
            roles.entry(*r).or_insert(w.role);
        }
    }
    let reroutes = layout
        .reroutes
        .iter()
        .enumerate()
        .map(|(i, (id, p))| Reroute { id: id.to_string().into(), pos: point(p[0], p[1]), role: roles.get(&(i as u32)).copied().unwrap_or(SocketRole::File) })
        .collect();
    let frames = layout
        .frames
        .iter()
        .map(|(id, f)| Frame {
            id: id.to_string().into(),
            bounds: Bounds { origin: point(f.rect[0], f.rect[1]), size: size(f.rect[2], f.rect[3]) },
            title: f.title.clone().into(),
            label: label_index(&f.color).unwrap_or(1),
            locked: f.locked,
            mode: f.mode,
            grown: 0.0,
        })
        .collect();
    for w in &wires {
        let from = format!("{} · {}", nodes[w.from.0 as usize].title, nodes[w.from.0 as usize].outputs[w.from.1 as usize].label);
        nodes[w.to.0 as usize].inputs[w.to.1 as usize].source = Some(from.into());
        let note = super::asset_node::sends(&nodes[w.to.0 as usize].inputs[w.to.1 as usize], &nodes[w.from.0 as usize], &doc.assets);
        if note.is_some() {
            nodes[w.to.0 as usize].inputs[w.to.1 as usize].note = note;
            rows::relayout(&mut nodes[w.to.0 as usize]);
        }
    }
    let mut graph = CanvasGraph::new(nodes, wires, reroutes, frames);
    graph.named = super::wires::named_pairs(&graph, doc_nodes);
    graph
}

#[cfg(test)]
mod tests {
    /// Issue #150: the encoder node of a template names the encoder it waits for, in its field.
    #[test]
    fn an_open_slot_says_what_it_needs() {
        let slot = |json| serde_json::from_value::<graft_types::ModelRef>(json).expect("a model reference");
        let open = slot(serde_json::json!({"name": "*", "kind": "text_encoder", "arch": "qwen3vl_8b"}));
        let says = |message: &str| super::needs(&crate::display::message(message, &[], &|_| None)).map(|s| s.to_string());
        assert_eq!(says(&open.not_installed_but(Some("Qwen3-VL-8B text encoder (int8)"))).as_deref(), Some("needs Qwen3-VL-8B text encoder (int8)"));
        assert_eq!(says(&open.not_installed()).as_deref(), Some("needs the Qwen3-VL 8B text encoder"));
        let named = slot(serde_json::json!({"name": "a.safetensors", "kind": "text_encoder"}));
        assert_eq!(says(&named.not_installed()), None);
    }

    /// While it is downloaded the field does not go on asking for it.
    #[test]
    fn a_model_on_its_way_is_not_asked_for() {
        use super::super::model::{CanvasGraph, CanvasNode, InputRow, Issue, IssueKind, Value};
        let issue = |port: &str, download| Issue { error: true, message: format!("needs {port}: no installed file fits").into(), port: Some(port.to_owned().into()), fix: None, kind: IssueKind::Unavailable, locate: None, download, install: false };
        let known = Some(("graft-core".into(), "qwen".into()));
        let row = |name: &str| InputRow::new(super::port(&graft_types::PortName::new(name), None, &graft_types::TypeExpr::Var("T".into()), None, false), None, Value::Int(0));
        let mut node = CanvasNode { inputs: vec![row("clip"), row("own")], ..Default::default() };
        super::show_issues(&mut node, vec![issue("clip", known), issue("own", None)]);
        let mut graph = CanvasGraph::new(vec![node], Vec::new(), Vec::new(), Vec::new());
        let says = |g: &CanvasGraph| g.nodes[0].inputs.iter().map(|r| r.waits().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(says(&graph), ["needs clip", "needs own"]);
        super::show_coming(&mut graph, true);
        assert_eq!(says(&graph), ["getting clip", "needs own"], "one that no download brings is still asked for");
        super::show_coming(&mut graph, false);
        assert_eq!(says(&graph), ["needs clip", "needs own"]);
    }
}
