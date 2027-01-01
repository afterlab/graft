//! The add-node palette: a search field over the node catalog with fuzzy matching (letters in order,
//! word starts and runs score higher). Opened by Space / Shift+A at the pointer, by dropping a wire
//! on empty canvas (only node types that can take the wire are listed, and the added node is wired
//! to it) or from a link's context menu (the picked node is inserted on the link). Arrows move,
//! Enter adds, Escape closes. With an empty query the list is the browsable category tree of the
//! installed nodes (Right and Left expand and collapse, Enter on a category toggles it). In find mode
//! (Edit > Find Node…, `find`) it lists the nodes and frames of the graph on screen instead.

use gpui_kit::component::input::{Enter, Escape, Input, InputState, MoveDown, MovePageDown, MovePageUp, MoveUp};
use crate::tip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_graph::{EditOp, Item, SelectOp, Transaction};
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};
use graft_types::*;
use std::collections::{BTreeMap, HashSet};

use super::labels;
use super::menu_tree::CatTree;
use super::suggest::Habits;
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::editor::Entry;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// What the added node is wired to.
#[derive(Clone, Debug)]
pub enum PendingLink {
    /// A wire dragged out of this output (its type, when known).
    FromOutput(OutPortRef, Option<Type>),
    /// A wire dragged out of this empty input.
    FromInput(InPortRef, Option<Type>),
    /// Insert on the link into this input (the type its source carries).
    OnLink(InPortRef, Option<Type>),
}

pub struct Palette {
    pub at: Point<Pixels>,
    pub graph_at: Point<f32>,
    pub link: Option<PendingLink>,
    /// The declared type of the dragged socket when its type is not bound yet (a loader with no file chosen).
    src: Option<TypeExpr>,
    pub query: Entity<InputState>,
    seen_query: Option<String>,
    /// Catalog entries the link allows, then the ones matching the query, best first.
    allowed: Vec<usize>,
    pub matches: Vec<usize>,
    pub highlight: usize,
    /// The category tree of the allowed nodes and which categories are open (browse view).
    tree: CatTree,
    /// The starred nodes and the recently added ones (not starred) the browse view lists first.
    pinned: Vec<usize>,
    used: Vec<usize>,
    /// What the browse view offers first, under its title.
    suggested: (&'static str, Vec<usize>),
    /// The view as it was before the arrows of Find Node moved it.
    left: Option<Viewport>,
    expanded: HashSet<usize>,
    /// The visible rows: the tree while the query is empty, else the matches.
    rows: Vec<Row>,
    browsing: bool,
    /// Find mode: the nodes and frames of the graph on screen (rows index it).
    find: Option<Vec<super::find::Found>>,
    /// The list scrolls (wheel, scrollbar); the arrow keys keep the lit row in view.
    scroll: UniformListScrollHandle,
}

/// One palette row.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Row {
    /// A title over the starred and recent nodes (not pickable).
    Heading(&'static str),
    Cat { id: usize, depth: usize },
    Entry { ix: usize, depth: usize },
    /// A node or frame of the graph (find mode).
    Node { at: usize },
}

impl Palette {
    /// The browse rows: open categories with their sub-categories and nodes below them.
    fn browse_rows(&self) -> Vec<Row> {
        fn walk(p: &Palette, id: usize, depth: usize, out: &mut Vec<Row>) {
            let cat = &p.tree.cats[id];
            for &c in &cat.children {
                out.push(Row::Cat { id: c, depth });
                if p.expanded.contains(&c) {
                    walk(p, c, depth + 1, out);
                }
            }
            out.extend(cat.entries.iter().map(|&ix| Row::Entry { ix, depth }));
        }
        let mut out = Vec::new();
        for (title, list) in [(self.suggested.0, &self.suggested.1), ("Favourites", &self.pinned), ("Recent", &self.used)] {
            if !list.is_empty() {
                out.push(Row::Heading(title));
                out.extend(list.iter().map(|&ix| Row::Entry { ix, depth: 1 }));
            }
        }
        if !out.is_empty() {
            out.push(Row::Heading("All nodes"));
        }
        walk(self, 0, 0, &mut out);
        out
    }

    /// The first row a key can light (past the headings).
    fn first_row(&self) -> usize {
        self.rows.iter().position(|r| !matches!(r, Row::Heading(_))).unwrap_or(0)
    }

    /// The starred nodes and the recent ones that the link allows, in the order they were starred or used.
    fn pins(entries: &[Entry], allowed: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let find = |id: &String| allowed.iter().copied().find(|&i| entries[i].ty.to_string() == *id);
        let pinned: Vec<usize> = crate::library::favourites().iter().filter_map(find).collect();
        let used = crate::library::recents().iter().filter_map(find).filter(|i| !pinned.contains(i)).collect();
        (pinned, used)
    }

    fn rebuild(&mut self, browsing: bool) {
        self.browsing = browsing;
        self.rows = if browsing { self.browse_rows() } else { self.matches.iter().map(|&ix| Row::Entry { ix, depth: 0 }).collect() };
    }
}

/// Fuzzy score of `query` against `text` (letters in order); `None` when they are not all there.
pub fn fuzzy(query: &str, text: &str) -> Option<i32> {
    let text: Vec<char> = text.to_lowercase().chars().collect();
    let mut score = 0;
    let mut at = 0;
    let mut last: Option<usize> = None;
    for q in query.to_lowercase().chars().filter(|c| !c.is_whitespace()) {
        let i = (at..text.len()).find(|&i| text[i] == q)?;
        let word_start = i == 0 || !text[i - 1].is_alphanumeric();
        score += 10 + if word_start { 20 } else { 0 } + if last == Some(i.wrapping_sub(1)) { 15 } else { 0 };
        score -= (i - at) as i32;
        last = Some(i);
        at = i + 1;
    }
    Some(score)
}

/// Whether an output declared as `expr` can feed a port of the concrete type `dst`.
pub(super) fn produces(expr: &TypeExpr, dst: &Type) -> bool {
    match expr {
        TypeExpr::Concrete(t) => connectable(t, &TypeExpr::Concrete(dst.clone()), &Bindings::default()).is_allowed(),
        TypeExpr::ArchVar { ctor, bound, .. } => {
            dst.arch_parts().is_some_and(|(c, arch)| c == *ctor && bound.as_ref().is_none_or(|b| arch.is_within(b)))
        }
        TypeExpr::Var(_) => true,
        TypeExpr::List(e) => matches!(dst, Type::List(inner) if produces(e, inner)),
    }
}

/// The input of a new node that a wire into port `name` lands on: the first part of a list, else the port.
fn landing(spec: &NodeSpec, name: PortName) -> PortName {
    match spec.inputs.iter().any(|p| p.name == name && p.variadic.is_some()) {
        true => PortName::new(format!("{name}.0")),
        false => name,
    }
}

fn accepts(spec: &NodeSpec, src: &Type) -> Option<(u8, PortName)> {
    let env = Bindings::for_spec(spec);
    spec.inputs
        .iter()
        .filter(|p| !p.const_only)
        .map(|p| (connectable(src, &p.ty, &env).rank(), p.name.clone()))
        .filter(|(rank, _)| *rank < 3)
        .min_by_key(|(rank, _)| *rank)
}

pub(super) fn producing(spec: &NodeSpec, dst: &Type) -> Option<PortName> {
    spec.fresh_outputs().find(|o| produces(&o.ty, dst)).map(|o| o.name.clone())
}

/// Whether two declared port types carry the same kind of value (`Latent<A>` and `Latent<sdxl>` do, `Latent<A>`
/// and `Vae<A>` do not). A type variable `T` matches anything. Used when the dragged socket's architecture is not
/// bound yet (a loader with no file chosen), so the wire still lands on a port of its kind.
fn same_kind(a: &TypeExpr, b: &TypeExpr) -> bool {
    let ctor = |e: &TypeExpr| match e {
        TypeExpr::ArchVar { ctor, .. } => Some(*ctor),
        TypeExpr::Concrete(t) => t.arch_parts().map(|(c, _)| c),
        _ => None,
    };
    match (a, b) {
        (TypeExpr::Var(_), _) | (_, TypeExpr::Var(_)) => true,
        (TypeExpr::List(x), TypeExpr::List(y)) => same_kind(x, y),
        (TypeExpr::Concrete(x), TypeExpr::Concrete(y)) if x.arch_parts().is_none() || y.arch_parts().is_none() => {
            connectable(x, &TypeExpr::Concrete(y.clone()), &Bindings::default()).is_allowed()
        }
        _ => ctor(a).is_some() && ctor(a) == ctor(b),
    }
}

/// Constants that fix a new node's architecture so that its port declared as `port` matches a wire of type `t`:
/// Empty latent dropped on a `Latent<flux1>` input gets `arch: flux1` (the type parameter bound from that input).
fn arch_presets(spec: &NodeSpec, port: &TypeExpr, t: &Type) -> BTreeMap<PortName, graft_graph::Input> {
    let mut out = BTreeMap::new();
    let (TypeExpr::ArchVar { var, .. }, Some((_, arch))) = (port, t.arch_parts()) else { return out };
    for tp in spec.type_params.iter().filter(|tp| tp.name == *var) {
        let Some(BindRule::FromInput(input) | BindRule::FromInputOrModelFile { input, .. }) = &tp.bind else { continue };
        let Some(p) = spec.inputs.iter().find(|p| p.name == *input) else { continue };
        let pick = p.constraints.choices.iter().filter(|c| arch.is_within(&ArchId::new(c.as_str()))).max_by_key(|c| c.len());
        if let Some(choice) = pick {
            out.insert(input.clone(), graft_graph::Input::Const { value: serde_json::Value::String(choice.clone()) });
        }
    }
    out
}

/// The first port of `ports` of the same kind as `src`, preferring a real match over a bare type variable.
fn kind_match<'a>(ports: impl Iterator<Item = (&'a PortName, &'a TypeExpr)> + Clone, src: &TypeExpr) -> Option<PortName> {
    // A source of any type (a bare variable) says nothing about the port: take the first one, as before.
    if matches!(src, TypeExpr::Var(_)) {
        return ports.into_iter().next().map(|(name, _)| name.clone());
    }
    let exact = ports.clone().find(|(_, ty)| !matches!(ty, TypeExpr::Var(_)) && same_kind(src, ty));
    exact.or_else(|| ports.into_iter().find(|(_, ty)| same_kind(src, ty))).map(|(name, _)| name.clone())
}

/// The inputs a dragged wire may land on (not constants; a list by its base name, see [`landing`]).
fn wired(spec: &NodeSpec) -> impl Iterator<Item = (&PortName, &TypeExpr)> + Clone {
    spec.inputs.iter().filter(|p| !p.const_only).map(|p| (&p.name, &p.ty))
}

fn outs(spec: &NodeSpec) -> impl Iterator<Item = (&PortName, &TypeExpr)> + Clone {
    spec.fresh_outputs().map(|o| (&o.name, &o.ty))
}

impl PendingLink {
    /// Whether the node can take the wire; `src` is the dragged socket's declared type when its type is not
    /// bound yet (then a port of the same kind, `Model` for `Model<A>`, is enough).
    fn allows(&self, spec: &NodeSpec, src: Option<&TypeExpr>) -> bool {
        match (self, src) {
            (PendingLink::FromOutput(_, Some(t)) | PendingLink::OnLink(_, Some(t)), _) => accepts(spec, t).is_some(),
            (PendingLink::FromInput(_, Some(t)), _) => producing(spec, t).is_some(),
            (PendingLink::FromOutput(_, None), Some(s)) => kind_match(wired(spec), s).is_some(),
            (PendingLink::FromInput(_, None), Some(s)) => kind_match(outs(spec), s).is_some(),
            _ => true,
        }
    }

    /// The node's first wired input takes the wire (its first output makes it): ranked first.
    fn first_fits(&self, spec: &NodeSpec, src: Option<&TypeExpr>) -> bool {
        let first_in = || wired(spec).next().map(|(_, ty)| ty);
        let real = |ty: &TypeExpr| !matches!(ty, TypeExpr::Var(_));
        match (self, src) {
            (PendingLink::FromOutput(_, Some(t)) | PendingLink::OnLink(_, Some(t)), _) => {
                first_in().is_some_and(|ty| real(ty) && connectable(t, ty, &Bindings::for_spec(spec)).rank() == 0)
            }
            (PendingLink::FromInput(_, Some(t)), _) => spec.fresh_outputs().next().is_some_and(|o| real(&o.ty) && produces(&o.ty, t)),
            (PendingLink::FromOutput(_, None), Some(s)) => first_in().is_some_and(|ty| real(ty) && same_kind(s, ty)),
            (PendingLink::FromInput(_, None), Some(s)) => spec.fresh_outputs().next().is_some_and(|o| real(&o.ty) && same_kind(s, &o.ty)),
            _ => false,
        }
    }

    fn describe(&self) -> String {
        match self {
            PendingLink::FromOutput(_, Some(t)) | PendingLink::OnLink(_, Some(t)) => format!("accepts {t}"),
            PendingLink::FromInput(_, Some(t)) => format!("produces {t}"),
            _ => "none".into(),
        }
    }
}

impl CanvasView {
    pub(super) fn open_palette(&mut self, at: Point<Pixels>, link: Option<PendingLink>, window: &mut Window, cx: &mut Context<Self>) {
        self.open_list(at, link, None, window, cx);
    }

    /// The palette over the catalog, or over `find` (the graph's nodes) in find mode.
    pub(super) fn open_list(&mut self, at: Point<Pixels>, link: Option<PendingLink>, find: Option<Vec<super::find::Found>>, window: &mut Window, cx: &mut Context<Self>) {
        self.context = None;
        self.close_menu(window, cx);
        let Some(canvas) = self.shared.bounds.get() else { return };
        let entries = self.editor.catalog().entries();
        let src = match &link {
            Some(PendingLink::FromOutput(from, None)) => self.declared_port(&from.node, from.port.as_str(), true),
            Some(PendingLink::FromInput(to, None)) => self.declared_port(&to.node, to.port.base(), false),
            _ => None,
        };
        let allowed: Vec<usize> = (0..entries.len()).filter(|&i| link.as_ref().is_none_or(|l| l.allows(&entries[i].spec, src.as_ref()))).collect();
        let filter = link.as_ref().map_or_else(|| "none".to_owned(), PendingLink::describe);
        let hint = if find.is_some() { "Find a node or frame in this workflow" } else { "Search nodes" };
        let query = cx.new(|cx| InputState::new(window, cx).placeholder(hint));
        query.update(cx, |s, cx| s.focus(window, cx));
        self.log(format_args!("palette open at {},{} entries={} filter={filter}", f32::from(at.x).round(), f32::from(at.y).round(), allowed.len()));
        let graph_at = self.viewport.to_graph(at, canvas);
        let tree = CatTree::build(entries, allowed.iter().copied());
        crate::library::follow(entries);
        let (pinned, used) = if find.is_some() { Default::default() } else { Palette::pins(entries, &allowed) };
        let suggested = match (&find, &link) {
            (Some(_), _) | (None, Some(PendingLink::OnLink(..))) => ("Suggested", Vec::new()),
            (None, Some(link)) => ("Suggested", self.suggested_for(link, src.as_ref(), &allowed)),
            (None, None) if pinned.is_empty() && used.is_empty() => ("Common", Habits::of_templates().common(entries)),
            (None, None) => ("Suggested", Vec::new()),
        };
        let mut palette = Palette { suggested, left: None, at, graph_at, link, src, query, seen_query: None, matches: allowed.clone(), allowed, highlight: 0, tree, pinned, used, expanded: HashSet::new(), rows: Vec::new(), browsing: true, find, scroll: UniformListScrollHandle::new() };
        palette.rebuild(true);
        palette.highlight = palette.first_row();
        self.palette = Some(palette);
        cx.notify();
    }

    pub(super) fn close_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(p) = self.palette.take() {
            // Nothing was picked: the view is where it was.
            if let Some(view) = p.left {
                self.viewport = view;
            }
            window.focus(&self.focus, cx);
            cx.notify();
        }
    }

    /// Re-filters the list when the query changed (each frame reads the field).
    pub(super) fn update_palette(&mut self, cx: &mut Context<Self>) {
        let Some(p) = self.palette.as_mut() else { return };
        let q = p.query.read(cx).value().to_string();
        if p.seen_query.as_deref() == Some(q.as_str()) {
            return;
        }
        if let Some(found) = &p.find {
            p.matches = super::find::rank(found, &q);
            p.rows = p.matches.iter().map(|&at| Row::Node { at }).collect();
            p.browsing = false;
            p.highlight = 0;
            let top: Vec<&str> = p.matches.iter().take(5).map(|&i| found[i].title.as_str()).collect();
            let line = format!("find query \"{q}\" -> {}", top.join(", "));
            p.seen_query = Some(q);
            self.log(format_args!("{line}"));
            cx.notify();
            return;
        }
        let entries = self.editor.catalog().entries();
        let (link, src) = (p.link.clone(), p.src.clone());
        let mut scored: Vec<(i32, usize, bool)> = p
            .allowed
            .iter()
            .filter_map(|&i| {
                let s = &entries[i].spec;
                // As over MCP when every word is in a name, a keyword or the category; else letters in order ("ldimg").
                let words = q.split_whitespace().count() as u32;
                let by_words = graft_registry::nodes::search::rank(s, &q).filter(|&r| words > 0 && r >= 15 * words);
                let aliases = s.keywords.iter().map(String::as_str).chain(s.comfy.iter().map(|c| c.class_type.as_str()));
                let by_alias = aliases.filter_map(|a| fuzzy(&q, a)).max().map(|v| v - 5);
                let best = [fuzzy(&q, &s.title).map(|v| v + 5), fuzzy(&q, &s.id), fuzzy(&q, &s.category).map(|v| v - 20), by_alias, by_words.map(|r| 1000 + r as i32)].into_iter().flatten().max();
                // A node whose first input takes the dragged wire (first output makes it) ranks first.
                let first = link.as_ref().is_some_and(|l| l.first_fits(s, src.as_ref()));
                best.map(|v| (v + if first { 40 } else { 0 }, i, by_words.is_some()))
            })
            .collect();
        if !q.trim().is_empty() {
            // Letters found here and there say little once some node has the words themselves.
            if scored.iter().any(|s| s.2) {
                scored.retain(|s| s.2);
            }
            scored.sort_by(|a, b| b.0.cmp(&a.0).then(entries[a.1].spec.title.cmp(&entries[b.1].spec.title)));
        }
        p.matches = scored.into_iter().map(|(_, i, _)| i).collect();
        p.rebuild(q.trim().is_empty());
        p.highlight = p.first_row();
        p.scroll.scroll_to_item(p.highlight, ScrollStrategy::Nearest);
        let first = p.seen_query.is_none();
        p.seen_query = Some(q.clone());
        if !first {
            let top: Vec<&str> = p.matches.iter().take(5).map(|&i| entries[i].spec.title.as_str()).collect();
            let line = format!("palette query \"{q}\" -> {}", top.join(", "));
            self.log(format_args!("{line}"));
        }
        cx.notify();
    }

    fn palette_move(&mut self, d: isize, cx: &mut Context<Self>) {
        if let Some(p) = self.palette.as_mut().filter(|p| !p.rows.is_empty()) {
            let n = p.rows.len() as isize;
            p.highlight = (p.highlight as isize + d).rem_euclid(n) as usize;
            // Headings are not stops.
            while matches!(p.rows[p.highlight], Row::Heading(_)) {
                p.highlight = (p.highlight as isize + d.signum()).rem_euclid(n) as usize;
            }
            p.scroll.scroll_to_item(p.highlight, ScrollStrategy::Nearest);
            self.look_at_found(cx);
            cx.notify();
        }
    }

    /// Find Node: the view follows the lit row.
    fn look_at_found(&mut self, cx: &mut Context<Self>) {
        let Some(p) = self.palette.as_ref() else { return };
        let (Some(found), Some(Row::Node { at })) = (&p.find, p.rows.get(p.highlight)) else { return };
        let Some(centre) = found.get(*at).and_then(|f| self.found_centre(&f.id)) else { return };
        let before = self.viewport;
        self.viewport.center = centre;
        if let Some(p) = self.palette.as_mut() {
            p.left.get_or_insert(before);
        }
        cx.notify();
    }

    /// Page Up and Page Down: as many rows as the list shows, stopping at the ends.
    fn palette_page(&mut self, down: bool, cx: &mut Context<Self>) {
        let Some(p) = self.palette.as_ref().filter(|p| !p.rows.is_empty()) else { return };
        let (at, page) = (p.highlight, tk::canvas::PALETTE_ROWS - 1);
        let by = if down { page.min(p.rows.len() - 1 - at) } else { page.min(at.saturating_sub(p.first_row())) };
        if by > 0 {
            self.palette_move(if down { by as isize } else { -(by as isize) }, cx);
        }
    }

    /// Right opens the lit category, Left closes it (or steps to its parent); browse view only.
    fn palette_fold(&mut self, open: bool, cx: &mut Context<Self>) -> bool {
        let Some(p) = self.palette.as_mut().filter(|p| p.browsing) else { return false };
        let Some(row) = p.rows.get(p.highlight).copied() else { return false };
        let depth = match row {
            Row::Cat { id, .. } if open => {
                p.expanded.insert(id);
                p.rebuild(true);
                cx.notify();
                return true;
            }
            Row::Cat { id, .. } if p.expanded.remove(&id) => {
                p.rebuild(true);
                cx.notify();
                return true;
            }
            Row::Cat { depth, .. } | Row::Entry { depth, .. } => depth,
            Row::Node { .. } | Row::Heading(_) => 0,
        };
        if open || depth == 0 {
            return false;
        }
        if let Some(parent) = p.rows[..p.highlight].iter().rposition(|r| matches!(r, Row::Cat { depth: d, .. } if *d < depth)) {
            p.highlight = parent;
            cx.notify();
        }
        true
    }

    fn palette_pick(&mut self, row: Option<usize>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(pal) = self.palette.as_mut() else { return };
        let at = row.unwrap_or(pal.highlight);
        match pal.rows.get(at).copied() {
            Some(Row::Cat { id, .. }) => {
                pal.highlight = at;
                if !pal.expanded.remove(&id) {
                    pal.expanded.insert(id);
                }
                pal.rebuild(true);
                cx.notify();
            }
            Some(Row::Entry { ix, .. }) => {
                let Some(p) = self.palette.take() else { return };
                window.focus(&self.focus, cx);
                let entry = self.editor.catalog().entries()[ix].clone();
                crate::library::note_used(&entry.ty.to_string());
                self.add_from_palette(&entry, p.graph_at, p.link, cx);
            }
            Some(Row::Node { at }) => {
                let Some(id) = self.palette.take().and_then(|p| p.find).and_then(|f| f.get(at).map(|n| n.id.clone())) else { return };
                window.focus(&self.focus, cx);
                match id {
                super::find::Target::Node(id) => self.show_node(&id, cx),
                super::find::Target::Frame(id) => self.jump_to_frame(&id, cx),
            }
            }
            Some(Row::Heading(_)) | None => {}
        }
    }

    /// Star or unstar the node type of palette row `ix` (a catalog index) and list it first (or not) at once.
    fn palette_star(&mut self, ix: usize, cx: &mut Context<Self>) {
        let entries = self.editor.catalog().entries();
        crate::library::toggle_favourite(&entries[ix].ty.to_string());
        let Some(p) = self.palette.as_mut() else { return };
        let lit = p.rows.get(p.highlight).copied();
        (p.pinned, p.used) = Palette::pins(entries, &p.allowed);
        if p.browsing {
            p.rebuild(true);
            p.highlight = lit.and_then(|l| p.rows.iter().position(|r| *r == l)).unwrap_or_else(|| p.first_row());
        }
        cx.notify();
    }

    /// One transaction: the node (wired to the pending link, or inserted on it); then it is selected.
    pub(super) fn add_from_palette(&mut self, entry: &Entry, at: Point<f32>, link: Option<PendingLink>, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let id = self.editor.doc().fresh_node_id(&scope);
        let title = entry.spec.title.clone();
        let x = match &link {
            Some(PendingLink::FromInput(..)) => at.x - tk::size(Size::NodeCardWidth),
            _ => at.x,
        };
        let presets = match &link {
            Some(PendingLink::FromInput(_, Some(t))) => producing(&entry.spec, t)
                .and_then(|p| entry.spec.outputs.iter().find(|o| o.name == p))
                .map(|o| arch_presets(&entry.spec, &o.ty, t))
                .unwrap_or_default(),
            Some(PendingLink::FromOutput(_, Some(t))) => accepts(&entry.spec, t)
                .and_then(|(_, p)| entry.spec.inputs.iter().find(|i| i.name == p))
                .map(|i| arch_presets(&entry.spec, &i.ty, t))
                .unwrap_or_default(),
            _ => BTreeMap::new(),
        };
        let add = EditOp::AddNode {
            scope: scope.clone(),
            id: Some(id.clone()),
            ty: entry.ty.clone(),
            inputs: presets,
            // The nearest free spot in view, never under another node, the dock or the canvas edge (the
            // view pans to one when the view has none).
            pos: Some({
                let spot = self.free_spot(point(x, at.y), super::place::estimate(&entry.spec));
                self.placed([spot.x, spot.y])
            }),
            title: None,
            props: BTreeMap::new(),
        };
        let first_input = || entry.spec.inputs.iter().find(|p| !p.const_only).map(|p| p.name.clone());
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        let (ops, label) = match link {
            None => (vec![add], format!("Add {title}")),
            Some(PendingLink::OnLink(link, _)) => {
                let op = EditOp::InsertOnLink { scope: scope.clone(), link: link.clone(), id: Some(id.clone()), ty: entry.ty.clone(), pos: [x, at.y] };
                (vec![op], format!("Insert {title} on link to {}", labels::input(&graph, &link)))
            }
            Some(PendingLink::FromOutput(from, ty)) => {
                let port = match (&ty, self.declared_port(&from.node, from.port.as_str(), true)) {
                    (Some(t), _) => accepts(&entry.spec, t).map(|(_, p)| p),
                    (None, Some(src)) => kind_match(wired(&entry.spec), &src),
                    (None, None) => first_input(),
                };
                let Some(port) = port else {
                    // Nothing on the new node takes this kind of value: add it unwired rather than make a wrong link.
                    drop(graph);
                    if self.transact(Transaction { ops: vec![add], label: Some(format!("Add {title}")), coalesce: None }, cx).is_some() {
                        self.select(SelectOp::Set(vec![Item::Node(scope, id)]), cx);
                    }
                    return;
                };
                let label = format!("Add {title} and connect from {}", labels::output(&graph, &from));
                let to = InPortRef { node: id.clone(), port: landing(&entry.spec, port) };
                (vec![add, EditOp::Connect { scope: scope.clone(), from, to }], label)
            }
            Some(PendingLink::FromInput(to, ty)) => {
                let out = match (&ty, self.declared_port(&to.node, to.port.base(), false)) {
                    (Some(t), _) => producing(&entry.spec, t),
                    (None, Some(dst)) => kind_match(outs(&entry.spec), &dst),
                    (None, None) => entry.spec.fresh_outputs().next().map(|o| o.name.clone()),
                };
                let Some(port) = out else { return };
                let label = format!("Add {title} and connect to {}", labels::input(&graph, &to));
                let from = OutPortRef { node: id.clone(), port };
                (vec![add, EditOp::Connect { scope: scope.clone(), from, to }], label)
            }
        };
        drop(graph);
        if self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx).is_some() {
            self.select(SelectOp::Set(vec![Item::Node(scope, id)]), cx);
        }
    }

    /// The suggestions for a dragged wire.
    fn suggested_for(&self, link: &PendingLink, src: Option<&TypeExpr>, allowed: &[usize]) -> Vec<usize> {
        let entries = self.editor.catalog().entries();
        let doc = self.editor.doc();
        let ty = |node: &NodeId| doc.node(self.editor.scope(), node).map(|n| n.ty.to_string());
        let (at, backwards) = match link {
            PendingLink::FromOutput(from, _) => (ty(&from.node).map(|t| (t, from.port.as_str().to_owned())), false),
            PendingLink::FromInput(to, _) => (ty(&to.node).map(|t| (t, to.port.base().to_owned())), true),
            PendingLink::OnLink(..) => (None, false),
        };
        let fits: Vec<usize> = allowed.iter().copied().filter(|&i| link.first_fits(&entries[i].spec, src)).collect();
        Habits::of_templates().suggested(at.as_ref().map(|(t, p)| (t.as_str(), p.as_str())), backwards, &fits, entries, &crate::library::recents())
    }

    /// The declared type of a port of a node in the current scope (an input by its base name).
    fn declared_port(&self, node: &NodeId, port: &str, output: bool) -> Option<TypeExpr> {
        let doc = self.editor.doc();
        if let graft_graph::Scope::Subgraph(id) = self.editor.scope()
            && super::project::is_fixed(node.as_str())
        {
            let sg = doc.subgraphs.get(id)?;
            return match output {
                true => sg.inputs.iter().find(|i| i.name.as_str() == port).map(|i| i.ty.clone()),
                false => sg.outputs.iter().find(|o| o.name.as_str() == port).map(|o| o.ty.clone()),
            };
        }
        let n = doc.scope_nodes(self.editor.scope())?.get(node)?;
        let spec = self.editor.instance_spec(&doc, n)?;
        if output {
            spec.outputs.iter().find(|o| o.name.as_str() == port).map(|o| o.ty.clone())
        } else {
            spec.inputs.iter().find(|p| p.name.as_str() == port).map(|p| p.ty.clone())
        }
    }

    /// What a screen reader says for a row: what it is, and what sets it apart.
    pub(super) fn row_name(&self, row: usize) -> String {
        let Some(p) = self.palette.as_ref() else { return String::new() };
        match p.rows.get(row) {
            Some(&Row::Cat { id, .. }) => {
                let state = if p.expanded.contains(&id) { "open" } else { "closed" };
                format!("{}, {} nodes, {state}", p.tree.cats[id].label, p.tree.count(id))
            }
            Some(&Row::Entry { ix, .. }) => {
                let spec = &self.editor.catalog().entries()[ix].spec;
                format!("{}, {}", crate::display::title(&spec.title), crate::display::category_of(spec))
            }
            Some(&Row::Node { at }) => p.find.as_ref().map_or_else(String::new, |found| {
                let n = &found[at];
                match node_tail(n) {
                    tail if tail.is_empty() => n.title.clone(),
                    tail => format!("{}, {tail}", n.title),
                }
            }),
            _ => String::new(),
        }
    }

    /// One row of the list; only those in view are built.
    fn palette_row(&self, row: usize, cx: &mut Context<Self>) -> Option<AnyElement> {
        let p = self.palette.as_ref()?;
        let entries = self.editor.catalog().entries();
        let lit = row == p.highlight;
        let name = self.row_name(row);
        let line = div()
            .id(ElementId::NamedInteger("palette-row".into(), row as u64))
            .role(Role::ListBoxOption)
            .aria_label(name)
            .aria_selected(lit)
            .aria_position_in_set(row + 1)
            .aria_size_of_set(p.rows.len())
            .when(lit, |d| d.aria_active_descendant())
            .debug_selector(|| format!("palette-row-{row}"))
            .h(px_size(Size::ListRow))
            .flex_none()
            .px(px_space(Space::S))
            .flex()
            .items_center()
            .justify_between()
            .gap(px_space(Space::S))
            .rounded(px_radius(Radius::Small))
            .cursor_pointer()
            .when(lit, |d| d.bg(theme::hsla(tk::selection_wash())))
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .on_click(cx.listener(move |this, _, window, cx| this.palette_pick(Some(row), window, cx)));
        // What is in a category stands under its name, with a line down from the caret of each around it.
        let level = match p.rows.get(row)? {
            Row::Cat { depth, .. } | Row::Entry { depth, .. } if p.browsing => *depth,
            _ => 0,
        };
        let step = px_size(Size::IconSmall) + px_space(Space::Xs);
        let guides = (0..level).map(move |at| {
            let caret = px_space(Space::S) + px_size(Size::IconSmall) / 2.0;
            div().absolute().top_0().bottom_0().left(caret + step * at as f32).border_l_1().border_color(theme::color(ColorRole::Border))
        });
        let line = match p.rows.get(row)? {
            Row::Cat { id, .. } => crate::rows::tree_item(line, level, Some(p.expanded.contains(id))),
            Row::Entry { .. } if p.browsing => crate::rows::tree_item(line, level, None),
            _ => line,
        };
        let line = (match *p.rows.get(row)? {
            Row::Heading(title) => {
                let title = div()
                    .h(px_size(Size::ListRow))
                    .flex_none()
                    .px(px_space(Space::S))
                    .flex()
                    .items_center()
                    .type_role(TypeRole::UiSmall)
                    .text_color(theme::color(ColorRole::Faint))
                    .child(title);
                return Some(title.into_any_element());
            }
            Row::Cat { id, .. } => {
                let caret = if p.expanded.contains(&id) { Icon::CaretDown } else { Icon::CaretRight };
                line.child(
                    div()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(px_space(Space::Xs))
                        .child(icon(caret, Size::IconSmall, ColorRole::Muted))
                        .child(div().truncate().type_role(TypeRole::UiSmallStrong).child(p.tree.cats[id].label.clone())),
                )
                .child(div().flex_none().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Faint)).child(p.tree.count(id).to_string()))
            }
            Row::Entry { ix, .. } => {
                let spec = &entries[ix].spec;
                let category = crate::display::category_of(spec);
                let tail = match p.browsing {
                    true => crate::display::prose(&spec.description, &super::project::port_ids(spec)),
                    false => category.rsplit(" / ").next().unwrap_or_default().to_owned(),
                };
                let whole = SharedString::from(format!("{}\n{category}", crate::display::title(&spec.title)));
                let line = line.tooltip(move |window, cx| Tooltip::new(whole.clone()).build(window, cx));
                let starred = crate::library::is_favourite(&entries[ix].ty.to_string());
                // The star stops the row's own click: it only toggles the favourite.
                let star = div()
                    .id(ElementId::NamedInteger("palette-star".into(), row as u64))
                    .flex_none()
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .on_mouse_down(MouseButton::Left, cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.palette_star(ix, cx);
                    }))
                    .child(icon(Icon::Star, Size::IconSmall, if starred { ColorRole::Accent } else { ColorRole::Faint }));
                line.child(div().flex_1().min_w_0().truncate().type_role(TypeRole::Ui).child(crate::display::title(&spec.title)))
                    .child(div().flex().flex_none().items_center().gap(px_space(Space::S)).child(div().flex_none().max_w(px_size(Size::PaletteTailMax)).truncate().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(tail)).child(star))
            }
            Row::Node { at } => {
                let n = &p.find.as_ref().expect("node rows only in find mode")[at];
                let kind = node_tail(n);
                line.child(div().flex_1().min_w_0().truncate().type_role(TypeRole::Ui).child(n.title.clone()))
                    .child(div().flex_none().max_w(px_size(Size::PaletteTailMax)).truncate().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(kind))
            }
        })
        .into_any_element();
        Some(div().relative().pb(px_space(Space::Xxs)).pl(step * level as f32).children(guides).child(line).into_any_element())
    }

    pub(super) fn palette_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let p = self.palette.as_ref()?;
        // Titled with the dragged socket's label ("Nodes that take Model"), never a type id.
        let label = |node: &NodeId, port: &str, output: bool| {
            let graph = self.shared.graph.borrow();
            let n = &graph.nodes[graph.find(node.as_str())? as usize];
            if output { n.outputs.iter().find(|o| o.name.as_ref() == port).map(|o| o.label.to_string()) } else { n.inputs.iter().find(|r| r.port.name.as_ref() == port).map(|r| r.port.label.to_string()) }
        };
        let header = match &p.link {
            None if p.find.is_some() => "Find Node".to_owned(),
            None => "Add Node".to_owned(),
            Some(PendingLink::OnLink(..)) => "Insert on link".to_owned(),
            Some(PendingLink::FromOutput(from, _)) => label(&from.node, from.port.as_str(), true).map_or_else(|| "Add Node".to_owned(), |l| format!("Nodes that take {l}")),
            Some(PendingLink::FromInput(to, _)) => label(&to.node, to.port.as_str(), false).map_or_else(|| "Add Node".to_owned(), |l| format!("Nodes that make {l}")),
        };
        let header_name = SharedString::from(header.clone());
        let pitch = px_size(Size::ListRow) + px_space(Space::Xxs);
        let rows = uniform_list("palette-rows", p.rows.len(), cx.processor(|this, range: std::ops::Range<usize>, _, cx| range.filter_map(|row| this.palette_row(row, cx)).collect::<Vec<_>>())).track_scroll(&p.scroll).size_full();
        let empty = p.rows.is_empty().then(|| {
            div().h(px_size(Size::ListRow)).px(px_space(Space::S)).flex().items_center().text_color(theme::color(ColorRole::Faint)).child("No node matches")
        });
        Some(
            deferred(
                anchored().position(p.at).snap_to_window_with_margin(px_space(Space::S)).child(
                    div()
                        .id("canvas-palette")
                        .child(crate::tip::modal("palette-mark"))
                        .key_context(crate::actions::ctx::PALETTE)
                        .occlude()
                        .capture_action(cx.listener(|this, _: &MoveUp, _, cx| {
                            this.palette_move(-1, cx);
                            cx.stop_propagation();
                        }))
                        .capture_action(cx.listener(|this, _: &MoveDown, _, cx| {
                            this.palette_move(1, cx);
                            cx.stop_propagation();
                        }))
                        .capture_action(cx.listener(|this, _: &MovePageUp, _, cx| {
                            this.palette_page(false, cx);
                            cx.stop_propagation();
                        }))
                        .capture_action(cx.listener(|this, _: &MovePageDown, _, cx| {
                            this.palette_page(true, cx);
                            cx.stop_propagation();
                        }))
                        .capture_action(cx.listener(|this, _: &Enter, window, cx| {
                            this.palette_pick(None, window, cx);
                            cx.stop_propagation();
                        }))
                        .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                            this.close_palette(window, cx);
                            cx.stop_propagation();
                        }))
                        .capture_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                            match e.keystroke.key.as_str() {
                                "up" => this.palette_move(-1, cx),
                                "down" => this.palette_move(1, cx),
                                "enter" => this.palette_pick(None, window, cx),
                                "right" if this.palette_fold(true, cx) => {}
                                "left" if this.palette_fold(false, cx) => {}
                                "escape" => this.close_palette(window, cx),
                                _ => return,
                            }
                            cx.stop_propagation();
                        }))
                        .on_mouse_down_out(cx.listener(|this, _, window, cx| this.close_palette(window, cx)))
                        .w(px_size(Size::PaletteWidth))
                        .p(px_space(Space::Xs))
                        .flex()
                        .flex_col()
                        .gap(px_space(Space::Xxs))
                        .rounded(px_radius(Radius::Medium))
                        .bg(theme::color(ColorRole::SurfaceRaised))
                        .border_1()
                        .border_color(theme::color(ColorRole::Border))
                        .elevation(Elevation::Popup)
                        .text_color(theme::color(ColorRole::Foreground))
                        .child(div().px(px_space(Space::Xs)).type_role(TypeRole::UiSmallStrong).text_color(theme::color(ColorRole::Muted)).child(header))
                        .child(Input::new(&p.query).aria_label(header_name.clone()))
                        .child(
                            div()
                                .id("palette-list")
                                .role(if p.browsing { Role::Tree } else { Role::ListBox })
                                .aria_label(header_name)
                                .relative()
                                .h(pitch * p.rows.len().min(tk::canvas::PALETTE_ROWS) as f32)
                                .child(rows)
                                .child(crate::pick_list::scrollbar(&p.scroll)),
                        )
                        .children(empty),
                ),
            )
            .with_priority(1)
            .into_any_element(),
        )
    }
}

/// The tail of a node in Find Node. Two of a kind are told apart by what is in them; a node with nothing of its own
/// says its type, when its title does not.
fn node_tail(n: &super::find::Found) -> String {
    match n.hint.is_empty() {
        false => n.hint.clone(),
        true if n.kind != n.title => n.kind.clone(),
        true => String::new(),
    }
}
