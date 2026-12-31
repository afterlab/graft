//! Where the panels are, and the window's regions: the workspace (workflow tabs and canvas) in the middle, the
//! left sidebar, the right sidebar and the bottom panel. Every panel tab can be docked in any region in any order
//! ([`Arrangement`]); a panel's home ([`PanelKind::home`]) is only where the first layout puts it.
//! All three regions start closed; the region that holds Outputs opens by itself once, at the first output, and
//! the one that holds the Log at the first log error.
//!
//! Opening a region builds it when the layout has none, so a toggle or a Window menu item never depends
//! on what a saved layout holds. A built region always holds the tabs the arrangement gives it, in its order.

use gpui_kit::base::Placement;
use gpui_kit::component::dock::{
    DockArea, DockLayout, DockPlacement, InsertTarget, PaneRef, PaneTree, PanelId,
};
use gpui_kit::*;
use graft_tokens as tk;
use serde::{Deserialize, Serialize};

use crate::panels::{PanelKind, PanelSet};
use crate::theme;

/// The regions around the workspace.
pub const REGIONS: [DockPlacement; 3] = [
    DockPlacement::Left,
    DockPlacement::Right,
    DockPlacement::Bottom,
];

/// Which region holds each panel, and the order of its tabs. One arrangement holds for every window size class.
/// A panel the app does not have now (the Assistant turned off) keeps its place, so it comes back there.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Names", into = "Names")]
pub struct Arrangement {
    /// The tabs of the left sidebar, the right sidebar and the bottom panel.
    tabs: [Vec<PanelKind>; 3],
}

/// How a move names its place: a region and the tab it goes before (`None`: after the last one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelMove {
    To(DockPlacement, Option<PanelKind>),
    /// One place towards the start (-1) or the end (+1) of its region's tabs.
    Along(isize),
}

fn slot(region: DockPlacement) -> Option<usize> {
    REGIONS.iter().position(|r| *r == region)
}

impl Default for Arrangement {
    /// Every panel at its home.
    fn default() -> Self {
        let mut tabs: [Vec<PanelKind>; 3] = Default::default();
        for kind in PanelKind::ALL {
            if let Some(i) = kind.home().and_then(slot) {
                tabs[i].push(kind);
            }
        }
        Self { tabs }
    }
}

impl Arrangement {
    /// The region that holds a panel; `None` for the graph, which is the workspace.
    pub fn region_of(&self, kind: PanelKind) -> Option<DockPlacement> {
        REGIONS
            .into_iter()
            .zip(&self.tabs)
            .find_map(|(region, tabs)| tabs.contains(&kind).then_some(region))
    }

    /// The tabs a region shows, in order: the panels it holds that the app has.
    pub fn tabs(&self, region: DockPlacement) -> impl Iterator<Item = PanelKind> + '_ {
        slot(region)
            .map_or(&[][..], |i| &self.tabs[i][..])
            .iter()
            .copied()
            .filter(|k| k.enabled())
    }

    /// Whether a region shows any tab.
    pub fn holds_tabs(&self, region: DockPlacement) -> bool {
        self.tabs(region).next().is_some()
    }

    /// The arrangement after a move; the same one when the move goes nowhere.
    pub fn moved(&self, kind: PanelKind, to: PanelMove) -> Self {
        let Some(from) = self.region_of(kind) else {
            return self.clone();
        };
        let (region, before) = match to {
            PanelMove::To(region, before) => (region, before),
            PanelMove::Along(by) => {
                let shown: Vec<PanelKind> = self.tabs(from).collect();
                let Some(at) = shown.iter().position(|k| *k == kind) else {
                    return self.clone();
                };
                let to = at as isize + by;
                if to < 0 || to >= shown.len() as isize {
                    return self.clone();
                }
                // Past the neighbour towards the end: before the one after it.
                let after = if by > 0 { to as usize + 1 } else { to as usize };
                (from, shown.get(after).copied())
            }
        };
        let Some(i) = slot(region) else {
            return self.clone();
        };
        if before == Some(kind) {
            return self.clone();
        }
        let mut next = self.clone();
        next.tabs
            .iter_mut()
            .for_each(|tabs| tabs.retain(|k| *k != kind));
        let at = before
            .and_then(|b| next.tabs[i].iter().position(|k| *k == b))
            .unwrap_or(next.tabs[i].len());
        next.tabs[i].insert(at, kind);
        next
    }

    /// Every panel once: one named twice keeps its first place, a missing one (new in this version) goes to its home.
    pub fn completed(mut self) -> Self {
        let mut seen = Vec::new();
        for tabs in &mut self.tabs {
            tabs.retain(|k| {
                *k != PanelKind::Graph && !seen.contains(k) && {
                    seen.push(*k);
                    true
                }
            });
        }
        for kind in PanelKind::ALL {
            if let Some(i) = kind.home().and_then(slot)
                && !seen.contains(&kind)
            {
                self.tabs[i].push(kind);
            }
        }
        self
    }
}

/// The arrangement as layout.json keeps it: panel names per region.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Names {
    #[serde(default)]
    left: Vec<String>,
    #[serde(default)]
    right: Vec<String>,
    #[serde(default)]
    bottom: Vec<String>,
}

impl TryFrom<Names> for Arrangement {
    type Error = String;

    /// A name this app does not know gives no arrangement: the default layout is used.
    fn try_from(names: Names) -> Result<Self, String> {
        let kinds = |names: Vec<String>| {
            names
                .iter()
                .map(|n| PanelKind::from_name(n).ok_or_else(|| format!("unknown panel {n:?}")))
                .collect::<Result<Vec<_>, _>>()
        };
        let tabs = [
            kinds(names.left)?,
            kinds(names.right)?,
            kinds(names.bottom)?,
        ];
        Ok(Self { tabs }.completed())
    }
}

impl From<Arrangement> for Names {
    fn from(a: Arrangement) -> Self {
        let [left, right, bottom] = a
            .tabs
            .map(|tabs| tabs.iter().map(|k| k.name().to_owned()).collect());
        Names {
            left,
            right,
            bottom,
        }
    }
}

/// A region's size before the user resizes it.
fn default_size(region: DockPlacement, window: &Window) -> Pixels {
    let view = window.viewport_size();
    let share = |length: Pixels, share: f32, min: f32, max: f32| {
        (length * share).clamp(theme::scaled(min), theme::scaled(max))
    };
    use tk::dock as d;
    match region {
        // A share of the window, so a short window keeps most of its height for the graph.
        DockPlacement::Bottom => share(
            view.height,
            d::BOTTOM_SHARE,
            d::BOTTOM_MIN_HEIGHT,
            d::BOTTOM_HEIGHT,
        ),
        // Pictures want room: a wide window gives them more of it.
        DockPlacement::Right => share(
            view.width,
            d::OUTPUTS_SHARE,
            d::SIDEBAR_WIDTH,
            d::OUTPUTS_WIDTH_MAX,
        ),
        _ => theme::scaled(d::SIDEBAR_WIDTH),
    }
}

/// Build a region with its tabs (but `except`, which is shown elsewhere still) at its default size, open.
fn build(
    area: &mut DockArea,
    region: DockPlacement,
    places: &Arrangement,
    except: Option<PanelKind>,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    let layout = places
        .tabs(region)
        .filter(|k| Some(*k) != except)
        .fold(DockLayout::tabs(), |l, kind| {
            l.panel_view(panels.handle(kind), cx)
        });
    area.set_dock(region, layout, window, cx);
    let size = default_size(region, window);
    area.set_dock_size(region, size, window, cx);
    area.set_dock_collapsible(region, true, window, cx);
    if !area.is_dock_open(region) {
        area.toggle_dock(region, window, cx);
    }
}

/// Open or close a region, building it first when the layout lacks it. A region without tabs stays closed.
pub fn set_open(
    area: &mut DockArea,
    region: DockPlacement,
    open: bool,
    places: &Arrangement,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    if open && !places.holds_tabs(region) {
        return;
    }
    if open && !area.has_dock(region) {
        build(area, region, places, None, panels, window, cx);
    } else if area.is_dock_open(region) != open {
        area.toggle_dock(region, window, cx);
    }
}

/// The panels of a region's layout, in tab order.
pub fn live_tabs(area: &DockArea, region: DockPlacement, panels: &PanelSet) -> Vec<PanelKind> {
    let mut ids = Vec::new();
    if let Some(tree) = area.layout(region) {
        tree.root().walk(&mut |node| {
            if let PaneRef::Tabs { panels: held, .. } = node.kind() {
                ids.extend(held.iter().copied());
            }
        });
    }
    ids.into_iter()
        .filter_map(|id| kind_of(id, panels))
        .collect()
}

fn kind_of(id: PanelId, panels: &PanelSet) -> Option<PanelKind> {
    PanelKind::ALL
        .into_iter()
        .find(|k| PanelId::from(panels.entity_id(*k)) == id)
}

/// The panel a region has selected.
pub fn selected(area: &DockArea, region: DockPlacement, panels: &PanelSet) -> Option<PanelKind> {
    let mut found = None;
    area.layout(region)?.root().walk(&mut |node| {
        if let PaneRef::Tabs {
            panels: ids,
            active_ix,
        } = node.kind()
        {
            found = found.or(ids.get(active_ix).copied());
        }
    });
    kind_of(found?, panels)
}

/// Open the region a panel is in and show the panel.
pub fn show(
    area: &mut DockArea,
    kind: PanelKind,
    places: &Arrangement,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    if let Some(region) = places.region_of(kind) {
        let new = !area.has_dock(region);
        set_open(area, region, true, places, panels, window, cx);
        if new && kind == PanelKind::Assistant && region != DockPlacement::Bottom {
            // Text to read wants more width than a list of files, in whichever sidebar the Assistant is.
            let size = default_size(region, window).max(theme::px_size(tk::Size::ChatPanelWidth));
            area.set_dock_size(region, size, window, cx);
        }
    }
    area.select_panel(PanelId::from(panels.entity_id(kind)), window, cx);
}

/// Where a panel lands in a region's layout to be its tab number `ix`.
fn target(tree: &PaneTree, ix: usize) -> InsertTarget {
    let mut group = None;
    tree.root().walk(&mut |node| {
        if group.is_none() && matches!(node.kind(), PaneRef::Tabs { .. }) {
            group = Some(node.id());
        }
    });
    match group {
        Some(node) => InsertTarget::Tabs {
            node,
            ix: Some(ix),
            activate: true,
        },
        // An empty region: the panel starts its tabs.
        None => InsertTarget::Split {
            node: tree.root().id(),
            placement: Placement::Right,
            size: None,
        },
    }
}

/// Put the live layout in line with a move from `old` to `new`: the panel goes to its new region and place and
/// shows there, the region opens, and the region it left closes when no tab is left in it.
pub fn move_panel(
    area: &mut DockArea,
    kind: PanelKind,
    old: &Arrangement,
    new: &Arrangement,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    let (Some(from), Some(to)) = (old.region_of(kind), new.region_of(kind)) else {
        return;
    };
    let id = PanelId::from(panels.entity_id(kind));
    let live = area
        .layout(from)
        .is_some_and(|t| t.panels().any(|p| p == id));
    if !area.has_dock(to) {
        build(area, to, new, live.then_some(kind), panels, window, cx);
    }
    let ix = new.tabs(to).position(|k| k == kind).unwrap_or(0);
    match (live, area.layout(to).map(|tree| target(tree, ix))) {
        (true, Some(target)) => area.move_panel(id, target, window, cx),
        // Not on screen anywhere yet: its region is built again with it in its place.
        (false, Some(_)) if !live_tabs(area, to, panels).contains(&kind) => {
            let layout = new
                .tabs(to)
                .fold(DockLayout::tabs(), |l, k| {
                    l.panel_view(panels.handle(k), cx)
                })
                .active_index(ix);
            area.set_dock(to, layout, window, cx);
        }
        _ => {}
    }
    if from != to && area.is_dock_open(from) && !new.holds_tabs(from) {
        area.toggle_dock(from, window, cx);
    }
    show(area, kind, new, panels, window, cx);
}

/// Replace everything in `area` with the default arrangement.
pub fn install_default(
    area: &mut DockArea,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    let center = DockLayout::tabs().panel_view(panels.handle(PanelKind::Graph), cx);
    area.set_center(center, window, cx);
    // A region is built when it first opens, so its default size fits the window as it is then.
    for region in REGIONS {
        area.remove_dock(region, window, cx);
    }
}

/// What `count` open sidebars may take together of a window `width` wide (design px): the workspace keeps its share.
/// At a large scale in a small window the sidebars keep what they need, up to half of it.
pub fn room(width: f32, count: usize) -> f32 {
    use tk::dock::{SIDEBAR_MIN, WORKSPACE_MIN, WORKSPACE_SHARE};
    let workspace = WORKSPACE_MIN.max(width * WORKSPACE_SHARE);
    let least = (SIDEBAR_MIN * count as f32).min(width / 2.0);
    (width - workspace).max(least)
}

/// The widths both sidebars get in a window `width` wide (design px; a closed one is 0): as asked, or the wider one
/// gives way first until the workspace has its share.
fn fitted(width: f32, left: f32, right: f32) -> (f32, f32) {
    let open = [left, right].iter().filter(|w| **w > 0.0).count();
    let room = room(width, open);
    if left + right <= room {
        return (left, right);
    }
    let half = room / 2.0;
    match (left <= half, right <= half) {
        (true, _) => (left, room - left),
        (_, true) => (room - right, right),
        _ => (half, half),
    }
}

/// The sizes the user gave the regions. A window that cannot afford one shows it smaller; it is kept here and saved, so
/// it comes back in a larger window.
#[derive(Debug, Default)]
pub struct Wishes([Option<Wish>; 3]);

#[derive(Clone, Copy, Debug)]
struct Wish {
    size: Pixels,
    /// What the region got for it. Another size in the layout is a new wish.
    given: Pixels,
}

impl Wishes {
    /// Takes over what the user changed (a dragged divider, a region just built).
    pub fn follow(&mut self, area: &DockArea) {
        for (region, wish) in REGIONS.into_iter().zip(&mut self.0) {
            let now = area.has_dock(region).then(|| area.dock_size(region));
            let Some(now) = now.flatten() else {
                *wish = None;
                continue;
            };
            if !wish.is_some_and(|w| (w.given - now).abs() < px(0.5)) {
                *wish = Some(Wish {
                    size: now,
                    given: now,
                });
            }
        }
    }

    pub fn of(&self, region: DockPlacement) -> Option<Pixels> {
        Some(self.0[slot(region)?]?.size)
    }
}

/// Gives every open region what the user wants of it, as far as the window can afford it: the workspace is never
/// squeezed out by a layout of a larger screen.
pub fn fit(
    area: &mut DockArea,
    wishes: &mut Wishes,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    wishes.follow(area);
    let (view, scale) = (window.viewport_size(), theme::ui_scale());
    let want = |region| match (area.is_dock_open(region), wishes.of(region)) {
        (true, Some(size)) => f32::from(size) / scale,
        _ => 0.0,
    };
    let [left, right, bottom] = REGIONS.map(want);
    // A width saved at a smaller scale is too little to read at a larger one.
    let [left, right] = [left, right].map(|w| match w > 0.0 {
        true => w.max(tk::dock::SIDEBAR_MIN),
        false => w,
    });
    let (left, right) = fitted(f32::from(view.width) / scale, left, right);
    let height = f32::from(view.height) / scale * (1.0 - tk::dock::WORKSPACE_SHARE);
    let sizes = [left, right, bottom.min(height)];
    for ((region, wish), size) in REGIONS.into_iter().zip(&mut wishes.0).zip(sizes) {
        let (Some(wish), true) = (wish, size > 0.0) else {
            continue;
        };
        let size = theme::scaled(size);
        if (size - wish.given).abs() >= px(0.5) {
            area.set_dock_size(region, size, window, cx);
            wish.given = area.dock_size(region).unwrap_or(size);
        }
    }
}

impl crate::shell::Shell {
    /// The region of the Log opens on it at the first error, when the bottom panel has not been open yet. A run opens
    /// nothing, not even when it fails or cannot start: the Run widget says so, and must not move away from the pointer.
    pub(crate) fn open_bottom_on_activity(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(seen) = self.bottom_waiting else {
            return;
        };
        let bridge = self.bridge.read(cx);
        let len = bridge.log_len();
        let error = (seen..len).any(|i| {
            bridge
                .log_line(i)
                .is_some_and(|l| l.severity == crate::bridge::Severity::Error && l.source != "run")
        });
        self.bottom_waiting = Some(len);
        let runs = bridge.board().jobs().next().is_some();
        // What a run did wrong the widget says, with a button that shows it.
        if !error || runs {
            return;
        }
        self.bottom_waiting = None;
        if !self.panel_region_open(PanelKind::Log, cx) {
            self.show_panel(PanelKind::Log, window, cx);
        }
    }

    /// Outputs opens by itself once: at the first output, when it has not been shown yet. Its region, wherever it
    /// is; an open region that shows another panel stays as it is.
    pub(crate) fn open_outputs_on_first(
        &mut self,
        event: &graft_core::EngineEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use graft_engine::{OutputKind, RunEvent};
        let graft_core::EngineEvent::Run { run } = event else {
            return;
        };
        let (RunEvent::NodeOutputs { outputs, .. } | RunEvent::JobFinished { outputs, .. }) = run
        else {
            return;
        };
        if self.outputs_waiting
            && !self.panel_region_open(PanelKind::Outputs, cx)
            && outputs.iter().any(|o| o.kind == OutputKind::Saved)
        {
            self.outputs_waiting = false;
            self.show_panel(PanelKind::Outputs, window, cx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Arrangement, PanelMove, fitted};
    use crate::panels::PanelKind::{self, *};
    use gpui_kit::component::dock::DockPlacement::{Bottom, Left, Right};
    use graft_tokens::dock::WORKSPACE_MIN;

    fn tabs(a: &Arrangement) -> [Vec<PanelKind>; 3] {
        [Left, Right, Bottom].map(|r| a.tabs(r).collect())
    }

    #[test]
    fn every_panel_starts_at_its_home() {
        let a = Arrangement::default();
        assert_eq!(
            tabs(&a),
            [
                vec![Workflows, Templates],
                vec![Outputs, Models, Assistant],
                vec![Queue, Log]
            ]
        );
        assert_eq!(a.region_of(Graph), None, "the graph stays in the middle");
    }

    #[test]
    fn a_tab_goes_to_any_region_in_any_order() {
        let a = Arrangement::default()
            .moved(Assistant, PanelMove::To(Left, Some(Workflows)))
            .moved(Workflows, PanelMove::To(Right, None))
            .moved(Log, PanelMove::To(Left, Some(Templates)))
            .moved(Outputs, PanelMove::To(Bottom, Some(Queue)));
        assert_eq!(
            tabs(&a),
            [
                vec![Assistant, Log, Templates],
                vec![Models, Workflows],
                vec![Outputs, Queue]
            ]
        );
        let back = a.moved(Templates, PanelMove::To(Left, Some(Assistant)));
        assert_eq!(
            tabs(&back)[0],
            [Templates, Assistant, Log],
            "within its region too"
        );
        assert_eq!(
            a.moved(Log, PanelMove::To(Left, Some(Log))),
            a,
            "onto itself: nowhere"
        );
        assert_eq!(
            a.moved(Graph, PanelMove::To(Left, None)),
            a,
            "the graph does not move"
        );
    }

    #[test]
    fn move_left_and_right_step_over_one_tab() {
        let a = Arrangement::default();
        let b = a.moved(Outputs, PanelMove::Along(1));
        assert_eq!(tabs(&b)[1], [Models, Outputs, Assistant]);
        let c = b.moved(Outputs, PanelMove::Along(1));
        assert_eq!(tabs(&c)[1], [Models, Assistant, Outputs]);
        assert_eq!(
            c.moved(Outputs, PanelMove::Along(1)),
            c,
            "the last one stays"
        );
        assert_eq!(c.moved(Outputs, PanelMove::Along(-1)), b);
        assert_eq!(
            a.moved(Outputs, PanelMove::Along(-1)),
            a,
            "the first one stays"
        );
    }

    #[test]
    fn it_is_kept_by_name_and_a_new_or_twice_named_panel_is_set_right() {
        let a = Arrangement::default().moved(Assistant, PanelMove::To(Left, None));
        let json = serde_json::to_value(&a).expect("json");
        assert_eq!(
            json,
            serde_json::json!({"left": ["graft.workflows", "graft.templates", "graft.assistant"],
                "right": ["graft.outputs", "graft.models"], "bottom": ["graft.queue", "graft.log"]})
        );
        assert_eq!(
            serde_json::from_value::<Arrangement>(json).expect("read"),
            a
        );
        let short =
            serde_json::json!({"left": ["graft.log", "graft.log"], "bottom": ["graft.queue"]});
        let read: Arrangement = serde_json::from_value(short).expect("read");
        assert_eq!(
            tabs(&read),
            [
                vec![Log, Workflows, Templates],
                vec![Outputs, Models, Assistant],
                vec![Queue]
            ],
            "the missing ones at their homes"
        );
        let unknown = serde_json::json!({"left": ["graft.frames"]});
        assert!(serde_json::from_value::<Arrangement>(unknown).is_err());
    }

    #[test]
    fn the_assistant_turned_off_keeps_its_place() {
        let a = Arrangement::default().moved(Assistant, PanelMove::To(Bottom, Some(Log)));
        crate::panels::set_assistant(false);
        let shown = tabs(&a);
        let moved = a.moved(Log, PanelMove::To(Left, None));
        crate::panels::set_assistant(true);
        assert_eq!(shown[2], [Queue, Log], "not shown while off");
        assert_eq!(tabs(&moved)[2], [Queue, Assistant], "and back where it was");
    }

    #[test]
    fn sidebars_shrink_together_until_the_workspace_fits() {
        assert_eq!(fitted(1600.0, 300.0, 320.0), (300.0, 320.0));
        let (l, r) = fitted(900.0, 400.0, 400.0);
        assert_eq!(l, r);
        assert!((900.0 - l - r - WORKSPACE_MIN).abs() < 0.01);
        assert_eq!(fitted(900.0, 0.0, 0.0), (0.0, 0.0));
        // A layout of a 4K window in a small one: the wide panel gives way, the canvas keeps two fifths.
        let (l, r) = fitted(1896.0, 286.0, 1240.0);
        assert_eq!(l, 286.0);
        assert!((r - (1896.0 * 0.6 - 286.0)).abs() < 0.01, "{r}");
        assert_eq!(fitted(3840.0, 286.0, 1240.0), (286.0, 1240.0));
        // At 200 % in a small window a panel can still be read.
        assert_eq!(fitted(550.0, 0.0, 300.0), (0.0, 220.0));
    }
}
