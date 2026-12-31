//! Asset nodes: each output that is read becomes a loader of that file, a text its content, and a whole asset in the
//! socket of a node that takes one the reference nodes of its files.

use super::find::{Found, FoundFile, Problem, find};
use super::{add, listed, load, node_type, output_like, plural, port};
use crate::flat::{FIn, Flat, Idx};
use crate::prune::Tgt;
use crate::{Ctx, State};
use graft_graph::{NodeAsset, NodeMode, assets::is_asset_node};
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::Arc;

pub(crate) fn nodes(cx: &Ctx<'_>, st: &mut State, flat: &mut Flat, tgts: &mut Vec<Tgt>) {
    let here: Vec<Idx> = (0..flat.nodes.len())
        .filter(|&i| {
            let n = &flat.nodes[i];
            n.alive && n.mode == NodeMode::Active && is_asset_node(&n.ty)
        })
        .collect();
    for i in here {
        let mut read: BTreeSet<PortName> = flat.consumers()[i]
            .iter()
            .map(|(_, _, out)| out.clone())
            .collect();
        read.extend(tgts.iter().filter_map(|t| match t {
            Tgt::Out { src, .. } => match flat.chase(src) {
                FIn::Link(j, out) if j == i => Some(out),
                _ => None,
            },
            Tgt::Node(_) => None,
        }));
        one(cx, st, flat, tgts, i, read);
    }
}

fn one(
    cx: &Ctx<'_>,
    st: &mut State,
    flat: &mut Flat,
    tgts: &mut Vec<Tgt>,
    i: Idx,
    mut read: BTreeSet<PortName>,
) {
    let (origin, path) = (flat.nodes[i].origin.clone(), flat.nodes[i].path.clone());
    let error = |st: &mut State, p: &Problem, port: Option<&PortName>| {
        st.diags
            .error(p.code, p.message.clone(), &origin, &path, port);
    };
    let text = |flat: &Flat, name: &str| {
        let value = flat.constant(i, &port(name)).and_then(Value::as_str);
        value.unwrap_or_default().trim().to_owned()
    };
    let name = text(flat, "asset");
    let Some(found) = find(cx, &name) else {
        let p = if name.is_empty() {
            Problem::new("input.required", "choose an asset")
        } else {
            let name = name.trim_start_matches('@');
            Problem::new(
                "asset.unbound",
                format!("this workflow has no asset called @{name}. Choose it again in this node"),
            )
        };
        return error(st, &p, Some(&port("asset")));
    };
    let mut report = NodeAsset {
        scope: origin.scope.clone(),
        node: origin.node.clone(),
        path: path.to_string(),
        asset: found.named(),
        notes: Vec::new(),
    };
    if let Some(p) = &found.missing {
        report.notes.push(p.note(true));
        st.assets.nodes.push(report);
        return error(st, p, Some(&port("asset")));
    }
    // "Run this node": everything the asset has.
    let whole = tgts
        .iter()
        .position(|t| matches!(t, Tgt::Node(j) if *j == i));
    if let Some(at) = whole {
        tgts.remove(at);
        for (out, kind) in [
            ("picture", FileKind::Picture),
            ("video", FileKind::Video),
            ("sound", FileKind::Sound),
        ] {
            if found.file(&text(flat, out), Some(kind)).is_some() {
                read.insert(port(out));
                let src = FIn::Link(i, port(out));
                tgts.push(Tgt::Out { name: None, src });
            }
        }
    }
    let mut problems = Vec::new();
    for out in &read {
        let kind = match out.as_str() {
            "picture" => Some(FileKind::Picture),
            "video" => Some(FileKind::Video),
            "sound" => Some(FileKind::Sound),
            "text" => Some(FileKind::Text),
            "file" => None,
            _ => {
                whole_asset(cx, st, flat, tgts, i, &found, &mut report);
                continue;
            }
        };
        let label = text(flat, out.as_str());
        let Some(file) = found.file(&label, kind) else {
            let what = kind.map_or("file", FileKind::as_str);
            let called = if label.is_empty() {
                String::new()
            } else {
                format!(" called {label}")
            };
            let have: Vec<String> = found.files.iter().map(|f| f.label.clone()).collect();
            let message = format!(
                "@{} has no {what}{called}; it has {}",
                found.name,
                listed(&have)
            );
            problems.push((Problem::new("asset.file_gone", message), out.clone()));
            continue;
        };
        let value = match kind {
            Some(FileKind::Text) => found.text_of(file).map(|t| FIn::Const(json!(t))),
            None => file
                .path
                .clone()
                .map(|p| FIn::Const(json!({"path": p.to_string_lossy()}))),
            _ => file.path.clone().and_then(|_| {
                load(cx, flat, i, file)
                    .map_err(|e| Problem::new("node.unknown", format!("@{}: {e}", found.name)))
            }),
        };
        match value {
            Ok(value) => {
                flat.alias.insert((i, out.clone()), value);
                used(&mut report, file);
            }
            Err(p) => problems.push((p, out.clone())),
        }
    }
    for (p, out) in &problems {
        report.notes.push(p.note(true));
        error(st, p, Some(out));
    }
    let left = flat.consumers()[i]
        .iter()
        .any(|(_, _, out)| out.as_str() == "asset");
    if problems.is_empty() && !left {
        flat.nodes[i].alive = false;
    }
    st.assets.nodes.push(report);
}

fn used(report: &mut NodeAsset, file: &FoundFile) {
    for f in report
        .asset
        .files
        .iter_mut()
        .filter(|f| f.label == file.label)
    {
        f.used = true;
    }
}

/// The whole asset in the socket of a node that takes one: in its place the reference nodes it names, one for each file.
fn whole_asset(
    cx: &Ctx<'_>,
    st: &mut State,
    flat: &mut Flat,
    tgts: &mut [Tgt],
    i: Idx,
    found: &Arc<Found>,
    report: &mut NodeAsset,
) {
    for (c, socket, out) in flat.consumers()[i].clone() {
        if out.as_str() != "asset" {
            continue;
        }
        let (origin, path) = (flat.nodes[c].origin.clone(), flat.nodes[c].path.clone());
        let mut note = |st: &mut State, p: Problem, stops: bool| {
            let severity = if stops {
                graft_graph::Severity::Error
            } else {
                graft_graph::Severity::Warning
            };
            report.notes.push(p.note(stops));
            st.diags
                .at(severity, p.code, p.message, &origin, &path, Some(&socket));
        };
        let spec = flat.nodes[c].spec.clone();
        let title = spec.title.clone();
        let socket_of = spec.references.as_ref();
        let small = socket_of
            .filter(|r| r.asset.as_ref() == Some(&socket))
            .and_then(|r| node_type(cx, &flat.nodes[c].plugin, r.node.as_deref()?));
        let decl = small.as_ref().and_then(|(_, s)| s.references.as_ref());
        let Some((small, decl, input)) = small
            .as_ref()
            .zip(decl)
            .and_then(|(s, r)| Some((s, r, r.input.clone()?)))
        else {
            let message = format!(
                "{title} takes a whole asset only straight from an Asset node; wire one of its files instead"
            );
            note(st, Problem::new("asset.no_references", message), true);
            continue;
        };
        let takes: Vec<&FoundFile> = found
            .files
            .iter()
            .filter(|f| !decl.sockets(f.kind).is_empty())
            .collect();
        let mut chosen: Vec<&FoundFile> = Vec::new();
        for f in &takes {
            let of_kind = chosen.iter().filter(|c| c.kind == f.kind).count();
            let most = decl.most.get(&f.kind).map_or(usize::MAX, |n| *n as usize);
            if of_kind < most && chosen.len() < decl.all.map_or(usize::MAX, |n| n as usize) {
                chosen.push(f);
            }
        }
        if let Some(p) = chosen.iter().find_map(|f| f.path.as_ref().err()) {
            note(st, p.clone(), true);
            continue;
        }
        if chosen.is_empty() {
            let message = format!("@{} has no file that {title} takes", found.name);
            note(st, Problem::new("asset.no_references", message), true);
            continue;
        }
        if chosen.len() < takes.len() {
            let message = format!(
                "{} of {} of @{} go in: {title} takes no more",
                chosen.len(),
                plural(FileKind::Other, takes.len()),
                found.name
            );
            note(st, Problem::new("asset.too_many", message), false);
        }
        let left: Vec<String> = (found.files.iter())
            .filter(|f| decl.sockets(f.kind).is_empty())
            .map(|f| f.label.clone())
            .collect();
        if !left.is_empty() {
            let message = format!(
                "@{}: {} stays out, {title} does not take it",
                found.name,
                listed(&left)
            );
            let p = Problem::new("asset.kind_left_out", message);
            report.notes.push(p.note(false));
            st.diags.at(
                graft_graph::Severity::Info,
                p.code,
                p.message,
                &origin,
                &path,
                Some(&socket),
            );
        }
        // The settings of the node hold for every file.
        let mut inputs = flat.nodes[c].inputs.clone();
        inputs.remove(&socket);
        let mut before = inputs.remove(&input);
        let mut last = None;
        for file in chosen {
            let link = match load(cx, flat, i, file) {
                Ok(link) => link,
                Err(e) => {
                    let message = format!("@{}: {e}", found.name);
                    st.diags
                        .error("node.unknown", message, &origin, &path, Some(&socket));
                    break;
                }
            };
            let mut mine = inputs.clone();
            mine.extend(before.take().map(|v| (input.clone(), v)));
            mine.insert(decl.sockets(file.kind)[0].clone(), link);
            used(report, file);
            if let Ok(n) = add(cx, flat, c, (&small.0, &small.1.id), mine) {
                last = Some(n);
                before = output_like(&small.1, &input).map(|out| FIn::Link(n, out));
            }
        }
        // The last of them is what this node was.
        if let (Some(last), Some(list), Some(out)) = (last, before, output_like(&spec, &input)) {
            flat.alias.insert((c, out), list);
            flat.nodes[c].alive = false;
            for tgt in tgts.iter_mut() {
                if matches!(tgt, Tgt::Node(j) if *j == c) {
                    *tgt = Tgt::Node(last);
                }
            }
        }
    }
}
