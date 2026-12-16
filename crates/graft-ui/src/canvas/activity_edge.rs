//! The edge indicator: while a node is executing off-screen, a pill at the canvas edge nearest to
//! it, with an arrow pointing there, the node's name and its step. A click pans to the node. It stays
//! clear of the minimap and zoom controls in the bottom-right corner and of the breadcrumb.

use gpui_kit::*;
use graft_tokens::activity::{self as act, ActivityPhase};
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::geometry;
use super::view::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

impl CanvasView {
    /// The pill and the direction it points, or none while the running node is in view (or nothing runs).
    pub(super) fn edge_indicator_element(&mut self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let canvas = self.shared.bounds.get()?;
        let activity = self.activity();
        let ix = activity.active?;
        let visual = activity.nodes.get(&ix).filter(|v| v.phase == ActivityPhase::Running)?;
        let (target, title) = {
            let graph = self.shared.graph.borrow();
            let node = graph.nodes.get(ix as usize)?;
            (self.viewport.rect_to_screen(geometry::node_bounds(node), canvas), node.title.clone())
        };
        if target.intersects(&canvas) {
            return None;
        }
        let (w, h) = (px(act::INDICATOR_WIDTH), px(act::INDICATOR_HEIGHT));
        let inset = px(act::INDICATOR_INSET);
        let top = inset + if self.editor.scope().is_root() { Pixels::ZERO } else { px_size(Size::Control) + px_space(Space::S) };
        let (min, max) = (point(canvas.origin.x + inset, canvas.origin.y + top), point(canvas.right() - inset - w, canvas.bottom() - inset - h));
        let c = target.center();
        let mut at = point((c.x - w / 2.0).max(min.x).min(max.x.max(min.x)), (c.y - h / 2.0).max(min.y).min(max.y.max(min.y)));
        let mut pill = Bounds::new(at, size(w, h));
        // Keep clear of the minimap and the zoom controls in the bottom-right corner.
        let reserved = self.group_geometry(canvas).map_or(Bounds::new(canvas.bottom_right(), size(Pixels::ZERO, Pixels::ZERO)), |g| g.bounds.dilate(px_space(Space::M)));
        if pill.intersects(&reserved) {
            at.x = if reserved.center().x > canvas.center().x { (reserved.origin.x - px_space(Space::M) - w).max(min.x) } else { (reserved.right() + px_space(Space::M)).min(max.x.max(min.x)) };
            if pill.intersects(&Bounds::new(point(at.x, at.y), size(w, h))) && at.x == min.x {
                at.y = (reserved.origin.y - px_space(Space::M) - h).max(min.y);
            }
            pill = Bounds::new(at, size(w, h));
        }
        let to = c - pill.center();
        let angle = f32::from(to.y).atan2(f32::from(to.x));
        let colour = theme::color(act::phase_role(ActivityPhase::Running));
        let path = self.runs.active()?.to_owned();
        let label: SharedString = format!("{title} · {}", visual.tag).into();
        Some(
            div()
                .id("active-edge")
                .absolute()
                .left(pill.origin.x - canvas.origin.x)
                .top(pill.origin.y - canvas.origin.y)
                .w(w)
                .h(h)
                .px(px_space(Space::S))
                .flex()
                .items_center()
                .gap(px_space(Space::S))
                .rounded(px_radius(Radius::Large))
                .border_1()
                .border_color(colour)
                .bg(theme::hsla(tk::color(ColorRole::SurfaceSunken).with_alpha(act::TAG_BACKDROP)))
                .elevation(tk::Elevation::Popup)
                .cursor_pointer()
                .type_role(TypeRole::UiSmallStrong)
                .text_color(theme::color(ColorRole::Foreground))
                .child(icon(Icon::CaretRight, Size::Icon, ColorRole::AccentHover).with_transformation(Transformation::rotate(radians(angle))))
                .child(div().flex_1().min_w_0().truncate().child(label))
                .on_click(cx.listener(move |this, _, _, cx| this.reveal_node(&path, cx)))
                .into_any_element(),
        )
    }
}
