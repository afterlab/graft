//! Layout ops: node positions, reroutes, routes, frames, viewport.

use super::*;

pub(super) fn move_nodes(w: &mut Work, scope: &Scope, ids: &[NodeId], delta: [f32; 2]) -> Result<Inverse, EditError> {
    for id in ids {
        w.node(scope, id)?;
    }
    let (mut moved, mut created) = (Vec::new(), Vec::new());
    let layout = w.doc.scope_layout_mut(scope);
    for id in ids {
        match layout.nodes.get_mut(id) {
            Some(l) => {
                l.pos = [l.pos[0] + delta[0], l.pos[1] + delta[1]];
                moved.push(id.clone());
            }
            None => {
                layout.nodes.insert(id.clone(), NodeLayout { pos: delta, ..NodeLayout::default() });
                created.push(id.clone());
            }
        }
    }
    let mut inverse = Vec::new();
    if !moved.is_empty() {
        inverse.push(EditOp::MoveNodes { scope: scope.clone(), ids: moved, delta: [-delta[0], -delta[1]] });
    }
    inverse.extend(created.into_iter().map(|id| EditOp::SetNodeLayout { scope: scope.clone(), id, layout: None }));
    Ok(inverse)
}

pub(super) fn set_node_layout(w: &mut Work, scope: &Scope, id: &NodeId, layout: &Option<NodeLayout>) -> Result<Inverse, EditError> {
    w.node(scope, id)?;
    let nodes = &mut w.doc.scope_layout_mut(scope).nodes;
    let prev = match layout {
        Some(l) => nodes.insert(id.clone(), l.clone()),
        None => nodes.remove(id),
    };
    Ok(vec![EditOp::SetNodeLayout { scope: scope.clone(), id: id.clone(), layout: prev }])
}

fn prefixed_id(w: &Work, id: &str, prefix: &str) -> Result<(), EditError> {
    if is_prefixed_id(id, prefix) {
        Ok(())
    } else {
        Err(w.bad(format!("{id} is not a valid id (expected {prefix}…, lower-case letters, digits and underscores)")))
    }
}

pub(super) fn add_reroute(w: &mut Work, scope: &Scope, id: &mut Option<RerouteId>, pos: [f32; 2]) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    let rid = match id.clone() {
        Some(r) => {
            prefixed_id(w, r.as_str(), "r_")?;
            if w.doc.scope_layout(scope).is_some_and(|l| l.reroutes.contains_key(&r)) {
                return Err(EditError::DuplicateId { id: r.to_string() });
            }
            w.mapped(Some(r.as_str()), r.as_str());
            r
        }
        None => {
            let g = w.doc.fresh_reroute_id(scope);
            w.mapped(None, g.as_str());
            *id = Some(g.clone());
            g
        }
    };
    w.doc.scope_layout_mut(scope).reroutes.insert(rid.clone(), pos);
    Ok(vec![EditOp::RemoveReroutes { scope: scope.clone(), ids: vec![rid] }])
}

pub(super) fn move_reroutes(w: &mut Work, scope: &Scope, ids: &[RerouteId], delta: [f32; 2]) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    let layout = w.doc.scope_layout_mut(scope);
    for id in ids {
        let p = layout.reroutes.get_mut(id).ok_or_else(|| EditError::InvalidOp { index: 0, reason: format!("unknown reroute {id}") })?;
        *p = [p[0] + delta[0], p[1] + delta[1]];
    }
    Ok(vec![EditOp::MoveReroutes { scope: scope.clone(), ids: ids.to_vec(), delta: [-delta[0], -delta[1]] }])
}

pub(super) fn remove_reroutes(w: &mut Work, scope: &Scope, ids: &[RerouteId]) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    if let Some(missing) = ids.iter().find(|id| !w.doc.scope_layout(scope).is_some_and(|l| l.reroutes.contains_key(*id))) {
        return Err(w.bad(format!("unknown reroute {missing}")));
    }
    let undo = w.snapshot(std::slice::from_ref(scope), false);
    let layout = w.doc.scope_layout_mut(scope);
    for id in ids {
        layout.reroutes.remove(id);
    }
    layout.routes.values_mut().for_each(|via| via.retain(|r| !ids.contains(r)));
    layout.routes.retain(|_, via| !via.is_empty());
    Ok(vec![undo])
}

/// Sets the reroutes a link passes through; an empty list removes the route.
pub(super) fn set_route(w: &mut Work, scope: &Scope, to: &InPortRef, via: &[RerouteId]) -> Result<Inverse, EditError> {
    let linked = matches!(w.node(scope, &to.node)?.inputs.get(&to.port), Some(Input::Link { .. }));
    if !linked && !w.trusted {
        return Err(w.bad(format!("{to} is not connected, so it has no route")));
    }
    let layout = w.doc.scope_layout_mut(scope);
    if let Some(missing) = via.iter().find(|r| !layout.reroutes.contains_key(*r)) {
        return Err(EditError::InvalidOp { index: 0, reason: format!("unknown reroute {missing}") });
    }
    let key = to.to_string();
    let prev = if via.is_empty() { layout.routes.remove(&key) } else { layout.routes.insert(key, via.to_vec()) };
    Ok(vec![EditOp::SetRoute { scope: scope.clone(), to: to.clone(), via: prev.unwrap_or_default() }])
}

pub(super) fn add_frame(w: &mut Work, scope: &Scope, id: &mut Option<FrameId>, frame: &Frame) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    let fid = match id.clone() {
        Some(f) => {
            prefixed_id(w, f.as_str(), "f_")?;
            if w.doc.scope_layout(scope).is_some_and(|l| l.frames.contains_key(&f)) {
                return Err(EditError::DuplicateId { id: f.to_string() });
            }
            w.mapped(Some(f.as_str()), f.as_str());
            f
        }
        None => {
            let g = w.doc.fresh_frame_id(scope);
            w.mapped(None, g.as_str());
            *id = Some(g.clone());
            g
        }
    };
    w.doc.scope_layout_mut(scope).frames.insert(fid.clone(), frame.clone());
    Ok(vec![EditOp::RemoveFrames { scope: scope.clone(), ids: vec![fid] }])
}

pub(super) fn update_frame(w: &mut Work, scope: &Scope, id: &FrameId, frame: &Frame) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    let slot = w
        .doc
        .scope_layout_mut(scope)
        .frames
        .get_mut(id)
        .ok_or_else(|| EditError::InvalidOp { index: 0, reason: format!("unknown frame {id}") })?;
    let prev = std::mem::replace(slot, frame.clone());
    Ok(vec![EditOp::UpdateFrame { scope: scope.clone(), id: id.clone(), frame: prev }])
}

pub(super) fn remove_frames(w: &mut Work, scope: &Scope, ids: &[FrameId]) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    let layout = w.doc.scope_layout_mut(scope);
    let mut inverse = Vec::new();
    for id in ids {
        let frame = layout.frames.remove(id).ok_or_else(|| EditError::InvalidOp { index: 0, reason: format!("unknown frame {id}") })?;
        inverse.push(EditOp::AddFrame { scope: scope.clone(), id: Some(id.clone()), frame });
    }
    Ok(inverse)
}

/// Never recorded in history, so there is nothing to undo.
pub(super) fn set_viewport(w: &mut Work, scope: &Scope, viewport: Viewport) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    w.doc.scope_layout_mut(scope).viewport = Some(viewport);
    Ok(Vec::new())
}
