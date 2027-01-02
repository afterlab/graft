//! Cards, rows, wires, reroutes and frames are numbered anew whenever the workflow is projected. [`Follow`] finds each one
//! of the projection before in the one after, by its id, and what the hand is on goes along: the running gesture, the open
//! option list, the context menu, the keyboard's place on a number and what the pointer rests on. What is gone is let go of.

use gpui_kit::*;
use std::collections::HashMap;

use super::context::Command;
use super::controls::Key;
use super::geometry;
use super::gesture::{Gesture, MoveDrag, Pending, ResizeTarget};
use super::hit::{Hit, Hover};
use super::model::{CanvasGraph, Side, Socket, Value, WidgetKind};
use super::view::CanvasView;

/// Where everything of one projection is in the next. The default one knows nothing: another graph is on screen.
#[derive(Default)]
pub(super) struct Follow {
    nodes: Vec<Option<u32>>,
    sockets: HashMap<Socket, Socket>,
    wires: Vec<Option<u32>>,
    reroutes: Vec<Option<u32>>,
    frames: Vec<Option<u32>>,
    /// Both have the same parts under the same numbers.
    same: bool,
}

/// The place of each of `was` in `is`.
fn places<'a>(was: impl Iterator<Item = &'a SharedString>, is: impl Iterator<Item = &'a SharedString>) -> Vec<Option<u32>> {
    let now: HashMap<&SharedString, u32> = is.zip(0..).collect();
    was.map(|id| now.get(id).copied()).collect()
}

fn in_place(places: &[Option<u32>], count: usize) -> bool {
    places.len() == count && places.iter().zip(0..).all(|(now, was)| *now == Some(was))
}

impl Follow {
    pub fn new(was: &CanvasGraph, is: &CanvasGraph) -> Self {
        let nodes = places(was.nodes.iter().map(|n| &n.id), is.nodes.iter().map(|n| &n.id));
        let mut sockets = HashMap::new();
        let mut same_rows = true;
        for (node, (old, now)) in was.nodes.iter().zip(&nodes).enumerate() {
            let Some(now) = *now else { continue };
            let new = &is.nodes[now as usize];
            same_rows &= old.ports().count() == new.ports().count();
            for (side, i, port) in old.ports() {
                // Most rows are where they were.
                let at = new.port(side, i).filter(|p| p.name == port.name).map(|_| i);
                let at = at.or_else(|| new.ports().find(|(s, _, p)| *s == side && p.name == port.name).map(|(_, i, _)| i));
                same_rows &= at == Some(i);
                if let Some(at) = at {
                    sockets.insert(Socket { node: node as u32, side, index: i as u16 }, Socket { node: now, side, index: at as u16 });
                }
            }
        }
        // A wire is the same one while both its ends are.
        let ends = |from: (u32, u16), to: (u32, u16)| (Socket { node: from.0, side: Side::Output, index: from.1 }, Socket { node: to.0, side: Side::Input, index: to.1 });
        let now: HashMap<(Socket, Socket), u32> = is.wires.iter().map(|w| ends(w.from, w.to)).zip(0..).collect();
        let wires: Vec<Option<u32>> = was
            .wires
            .iter()
            .map(|w| {
                let (from, to) = ends(w.from, w.to);
                now.get(&(*sockets.get(&from)?, *sockets.get(&to)?)).copied()
            })
            .collect();
        let reroutes = places(was.reroutes.iter().map(|r| &r.id), is.reroutes.iter().map(|r| &r.id));
        let frames = places(was.frames.iter().map(|f| &f.id), is.frames.iter().map(|f| &f.id));
        let same = same_rows && in_place(&nodes, is.nodes.len()) && in_place(&wires, is.wires.len()) && in_place(&reroutes, is.reroutes.len()) && in_place(&frames, is.frames.len());
        Self { nodes, sockets, wires, reroutes, frames, same }
    }

    pub fn node(&self, ix: u32) -> Option<u32> {
        *self.nodes.get(ix as usize)?
    }

    pub fn socket(&self, s: Socket) -> Option<Socket> {
        self.sockets.get(&s).copied()
    }

    /// An input row.
    pub fn key(&self, key: Key) -> Option<Key> {
        self.socket(Socket { node: key.0, side: Side::Input, index: key.1 }).map(|s| (s.node, s.index))
    }

    pub fn wire(&self, ix: u32) -> Option<u32> {
        *self.wires.get(ix as usize)?
    }

    pub fn reroute(&self, ix: u32) -> Option<u32> {
        *self.reroutes.get(ix as usize)?
    }

    pub fn frame(&self, ix: u32) -> Option<u32> {
        *self.frames.get(ix as usize)?
    }

    /// The input rows, for what is kept by their numbers.
    pub fn rows(self) -> HashMap<Key, Key> {
        let inputs = self.sockets.into_iter().filter(|(s, _)| s.side == Side::Input);
        inputs.map(|(was, is)| ((was.node, was.index), (is.node, is.index))).collect()
    }

    fn hit(&self, hit: Hit) -> Option<Hit> {
        Some(match hit {
            Hit::Widget(key) => Hit::Widget(self.key(key)?),
            Hit::Socket(s) => Hit::Socket(self.socket(s)?),
            Hit::Reroute(r) => Hit::Reroute(self.reroute(r)?),
            Hit::Node(ix) => Hit::Node(self.node(ix)?),
            Hit::NodeSize(ix, handle) => Hit::NodeSize(self.node(ix)?, handle),
            Hit::FrameCorner(f) => Hit::FrameCorner(self.frame(f)?),
            Hit::FrameTitle(f) => Hit::FrameTitle(self.frame(f)?),
            Hit::Wire(w) => Hit::Wire(self.wire(w)?),
            Hit::Canvas => Hit::Canvas,
        })
    }

    fn hover(&self, h: Hover) -> Hover {
        let node = |ix: Option<u32>| ix.and_then(|ix| self.node(ix));
        let socket = |s: Option<Socket>| s.and_then(|s| self.socket(s));
        let wire = |w: Option<u32>| w.and_then(|w| self.wire(w));
        Hover {
            node: node(h.node),
            socket: socket(h.socket),
            wire: wire(h.wire),
            card: node(h.card),
            info: node(h.info),
            link: wire(h.link),
            // A frame's corner has no number.
            resize: h.resize.and_then(|(ix, handle)| if ix == u32::MAX { Some(ix) } else { self.node(ix) }.map(|ix| (ix, handle))),
            row: socket(h.row),
        }
    }
}

/// The heights the pictures in the cards have stay until the pictures are looked at again, so nothing jumps meanwhile.
pub(super) fn keep_heights(was: &CanvasGraph, is: &mut CanvasGraph) {
    let old: HashMap<&SharedString, (f32, f32, bool)> = was.nodes.iter().filter(|n| n.media_height > 0.0 || n.preview > 0.0).map(|n| (&n.id, (n.media_height, n.preview, n.media.is_some()))).collect();
    for node in &mut is.nodes {
        let Some((media, preview, _)) = old.get(&node.id).filter(|(.., slot)| *slot == node.media.is_some()) else { continue };
        (node.media_height, node.preview) = (*media, *preview);
        super::rows::relayout(node);
    }
}

/// The value of a row that a pointer can hold, while no wire feeds it.
fn held(graph: &CanvasGraph, key: Key) -> Option<&Value> {
    let row = graph.nodes.get(key.0 as usize)?.inputs.get(key.1 as usize)?;
    matches!(row.widget, Some(WidgetKind::Slider { .. } | WidgetKind::Curve { .. })).then_some(&row.value).filter(|_| !row.linked)
}

impl CanvasView {
    /// After a projection: everything that holds numbers of `was` has those of the one on screen, or is let go.
    pub(super) fn follow(&mut self, follow: &Follow, was: &CanvasGraph) {
        self.follow_gesture(follow, was);
        self.follow_menus(follow, was);
        self.pressed_live = self.pressed_live.and_then(|ix| follow.node(ix));
        let row = |key: &Key| follow.key(*key);
        let tracks = self.actions.tracks.take();
        self.actions.tracks.replace(tracks.iter().filter_map(|(k, track)| Some((row(k)?, *track))).collect());
        let channels = self.actions.curve_channel.take();
        self.actions.curve_channel.replace(channels.iter().filter_map(|(k, channel)| Some((row(k)?, *channel))).collect());
        self.actions.numbers.follow(|key| follow.key(key));
    }

    /// The running gesture goes on with what it has hold of: what it has done so far is shown on the new projection, and
    /// what it does when it ends counts from there.
    fn follow_gesture(&mut self, follow: &Follow, was: &CanvasGraph) {
        let gesture = std::mem::replace(&mut self.gesture, Gesture::Idle);
        let name = gesture.name();
        let idle = matches!(gesture, Gesture::Idle);
        self.gesture = self.followed(gesture, follow, was).unwrap_or(Gesture::Idle);
        if !idle && matches!(self.gesture, Gesture::Idle) {
            self.log(format_args!("gesture ended: {name}, its item is gone"));
        }
        self.show_held();
    }

    fn followed(&self, gesture: Gesture, follow: &Follow, was: &CanvasGraph) -> Option<Gesture> {
        let mut graph = self.shared.graph.borrow_mut();
        Some(match gesture {
            Gesture::Idle | Gesture::Pan { .. } | Gesture::Marquee { .. } => gesture,
            Gesture::Pending(p) => Gesture::Pending(Pending { hit: follow.hit(p.hit)?, ..p }),
            Gesture::Move(m) => {
                let nodes: Vec<_> = m.nodes.iter().filter_map(|(ix, _)| follow.node(*ix)).map(|ix| (ix, graph.nodes[ix as usize].pos)).collect();
                let reroutes: Vec<_> = m.reroutes.iter().filter_map(|(ix, _)| follow.reroute(*ix)).map(|ix| (ix, graph.reroutes[ix as usize].pos)).collect();
                let frames: Vec<_> = m.frames.iter().filter_map(|(ix, _)| follow.frame(*ix)).map(|ix| (ix, graph.frames[ix as usize].bounds)).collect();
                if nodes.is_empty() && reroutes.is_empty() && frames.is_empty() {
                    return None;
                }
                Gesture::Move(MoveDrag { nodes, reroutes, frames, insert: m.insert.and_then(|w| follow.wire(w)), fits: Default::default(), ..m })
            }
            Gesture::Resize(mut r) => {
                (r.target, r.origin) = match r.target {
                    ResizeTarget::Frame(f) => {
                        let f = follow.frame(f)?;
                        (ResizeTarget::Frame(f), graph.frames[f as usize].bounds)
                    }
                    ResizeTarget::Node { ix, height } => {
                        let ix = follow.node(ix)?;
                        (ResizeTarget::Node { ix, height }, geometry::node_bounds(&graph.nodes[ix as usize]))
                    }
                };
                Gesture::Resize(r)
            }
            Gesture::Wire(mut w) => {
                w.fixed = follow.socket(w.fixed)?;
                w.picked = match w.picked {
                    Some(picked) => Some(follow.wire(picked)?),
                    None => None,
                };
                w.snap = w.snap.and_then(|s| follow.socket(s));
                w.ranks.get_mut().clear();
                Gesture::Wire(w)
            }
            Gesture::Slider { key, .. } => {
                let (key, start) = hold_on(follow, was, &mut graph, key)?;
                Gesture::Slider { key, start }
            }
            Gesture::Curve(mut drag) => {
                (drag.key, drag.start) = hold_on(follow, was, &mut graph, drag.key)?;
                Gesture::Curve(drag)
            }
        })
    }

    /// The open option list goes with its row while that offers the same in the same place, and the context menu stays while
    /// every number in it means the same; else they close.
    fn follow_menus(&mut self, follow: &Follow, was: &CanvasGraph) {
        if let Some(mut menu) = self.menu.take() {
            let key = follow.key(menu.key).filter(|key| self.offers(*key, &menu));
            self.actions.menu_open.set(key);
            match key {
                Some(key) => {
                    menu.key = key;
                    self.menu = Some(menu);
                }
                None => self.gone_menu = Some(menu),
            }
        }
        let fix = |graph: &CanvasGraph, ix: u32, n: usize| {
            let issue = graph.nodes.get(ix as usize)?.issues.get(n)?;
            Some((issue.message.clone(), issue.fix.as_ref()?.0.clone()))
        };
        let stays = |menu: &super::context_menu::ContextMenu| {
            let graph = self.shared.graph.borrow();
            let mut commands = menu.levels.iter().flat_map(|l| &l.items);
            follow.same && commands.all(|c| if let Command::ApplyFix(ix, n) = *c { fix(was, ix, n) == fix(&graph, ix, n) } else { true })
        };
        if self.context.as_ref().is_some_and(|m| !stays(m)) {
            self.drop_context();
        }
    }

    /// Closes the context menu where no window is at hand: the keyboard goes back to the canvas at the next frame.
    pub(super) fn drop_context(&mut self) {
        if let Some(menu) = self.context.take() {
            self.gone_context = Some(menu);
        }
    }

    /// The keyboard leaves the menus that [`Self::follow_menus`] closed and the rows that are gone.
    pub(super) fn leave_gone(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(menu) = self.gone_menu.take() {
            self.leave_menu(menu, None, window, cx);
        }
        let menu = self.gone_context.take().is_some_and(|m| m.focus.contains_focused(window, cx));
        if self.actions.numbers.left(window) || menu {
            window.focus(&self.focus, cx);
        }
    }

    /// What the pointer rests on, after a projection and once the cards are where they are now.
    pub(super) fn follow_hover(&mut self, follow: &Follow) {
        if self.hover == Hover::default() {
            return;
        }
        let was = follow.hover(self.hover);
        let under = self.shared.bounds.get().filter(|_| matches!(self.gesture, Gesture::Idle) && !self.card_hot.get());
        let now = under.map(|canvas| self.hover_at(self.pointer, canvas));
        self.hover = now.filter(|now| !self.keeps_card(&was, now, self.pointer, true)).unwrap_or(was);
    }
}

/// The value a pointer holds goes into its row again; with the row's number now and the value the document has.
fn hold_on(follow: &Follow, was: &CanvasGraph, is: &mut CanvasGraph, key: Key) -> Option<(Key, Value)> {
    let value = held(was, key)?.clone();
    let key = follow.key(key)?;
    let start = held(is, key)?.clone();
    is.nodes[key.0 as usize].inputs[key.1 as usize].value = value;
    Some((key, start))
}
