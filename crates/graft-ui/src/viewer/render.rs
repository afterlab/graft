//! The panel's frame, top to bottom: the selected output, its name and everyday actions, then the
//! thumbnails. What is for now and then sits in menus; comparing, the settings, the mask painter and the
//! guides and scopes each add one row over the view while they are on.

use gpui_kit::component::resizable::{resizable_panel, v_resizable};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_tokens as tk;

use super::arrange::Grouping;
use super::item::ItemId;
use super::keys::*;
use super::panel::{OutputsPanel, Step, ViewMode};
use super::route::{Group, MediaKind};
use super::split;
use super::ui::{icon_text_button, menu_button, text_button};
use super::surface::Xform;
use super::{guides, manifest_diff, overlay, scopes};
use crate::actions::ctx;
use crate::bridge::Severity;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::popup::{self, Item};
use crate::rows;
use crate::theme::{self, StyledExt};
use graft_core::{MarkFilter, OutputMark};
use graft_types::fs_util::size_label;

/// A panel narrower than this many minimum panel widths stacks the two sides of a comparison.
const COMPACT_PANEL_WIDTHS: f32 = 2.2;
/// How far from the divider a double click still counts as on it.
const DIVIDER_GRAB: f32 = 6.0;

/// The "More actions" button at the end of a clip's, sound's or mesh's control row in the viewer (for every
/// other output it sits in the row under the view). One closure for the life of the panel.
pub(super) fn more_in_player(panel: WeakEntity<OutputsPanel>) -> crate::media::RowExtra {
    std::rc::Rc::new(move |_, _| {
        let panel = panel.clone();
        crate::media::widgets::button("output-more", false)
            .child(crate::icons::icon_rem(Icon::MoreVertical, tk::Size::IconSmall, tk::ColorRole::Muted))
            .aria_label("More actions")
            .tooltip(|window, cx| popup::tooltip("More actions", window, cx))
            .on_click(move |e: &ClickEvent, window, cx| {
                panel
                    .update(cx, |this, cx| {
                        if let Some(id) = this.a {
                            popup::open(this.menu(id, cx), e.position(), window, cx);
                        }
                    })
                    .ok();
            })
            .into_any_element()
    })
}

impl OutputsPanel {
    /// The region header: Show in Folder, and the "..." menu with what is about the whole list.
    pub fn header_actions(panel: &Entity<Self>) -> Vec<AnyElement> {
        let (reveal, more) = (panel.clone(), panel.clone());
        vec![
            icon_button("outputs-reveal", Icon::FolderOpen, false, true)
                .aria_label("Show in Folder")
                .tooltip(|window, cx| popup::tooltip("Show in Folder", window, cx))
                .on_click(move |_, _, cx| reveal.update(cx, |p, cx| p.reveal(cx)))
                .into_any_element(),
            icon_button("outputs-more", Icon::MoreVertical, false, true)
                .aria_label("More")
                .tooltip(|window, cx| popup::tooltip("More", window, cx))
                .on_click(move |e, window, cx| {
                    let items = more.update(cx, |p, cx| p.list_menu(cx));
                    popup::open(items, e.position(), window, cx);
                })
                .into_any_element(),
        ]
    }

    /// Open Files, Refresh, the full view and what the list shows.
    fn list_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let me = cx.entity();
        let (open, refresh) = (me.clone(), me.clone());
        let mut items = vec![
            Item::new("Open Files…", move |_, cx| open.update(cx, |p, cx| p.open_dialog(cx))),
            Item::new("Refresh", move |_, cx| refresh.update(cx, |p, cx| p.refresh(cx))),
        ];
        items.push(Item::separator());
        items.extend(self.filter_menu(cx));
        items
    }

    /// Which outputs the list shows, and how it groups them.
    pub(super) fn filter_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let me = cx.entity();
        let mut items = Vec::new();
        let groups = self.groups();
        if groups.len() > 1 || self.filter.is_some() {
            let on = self.filter;
            let row = |label: &'static str, pick: Option<Group>| {
                let me = me.clone();
                Item::new(label, move |_, cx| {
                    me.update(cx, |p, cx| {
                        p.filter = pick;
                        p.show_marked(p.mark_filter, cx);
                    })
                })
                .checked(on == pick)
            };
            items.push(row("All Outputs", None));
            items.extend(groups.iter().map(|g| row(g.label(), Some(*g))));
            items.push(Item::separator());
        }
        let on = self.mark_filter;
        for (label, pick) in [
            ("Any Mark", None),
            ("Kept", Some(MarkFilter::Keep)),
            ("Rejected", Some(MarkFilter::Reject)),
            ("Not Marked Yet", Some(MarkFilter::Unmarked)),
        ] {
            let me = me.clone();
            items.push(Item::new(label, move |_, cx| me.update(cx, |p, cx| p.show_marked(pick, cx))).checked(on == pick));
        }
        items.push(Item::separator());
        for grouping in Grouping::ALL {
            let me = me.clone();
            let row = Item::new(grouping.label(), move |_, cx| me.update(cx, |p, cx| p.set_grouping(grouping, cx)));
            items.push(row.checked(self.grouping == grouping));
        }
        items
    }

    /// Show in Folder of the header: the selected output, else the outputs folder.
    fn reveal(&mut self, cx: &mut Context<Self>) {
        match (self.a, self.outputs_dir.clone()) {
            (Some(id), _) => self.show_in_folder(id, cx),
            (None, Some(dir)) => cx.open_with_system(&dir),
            _ => {}
        }
    }

    /// Everything an output can do: the "..." button under the view and the right click on a thumbnail.
    pub(super) fn menu(&self, id: ItemId, cx: &mut Context<Self>) -> Vec<Item> {
        let Some(item) = self.item(id) else {
            return Vec::new();
        };
        if self.chosen.contains(&id) {
            return self.menu_of_many(cx);
        }
        let me = cx.entity();
        let act = |label: &'static str, f: fn(&mut Self, ItemId, &mut Context<Self>)| {
            let me = me.clone();
            Item::new(label, move |_, cx| me.update(cx, |p, cx| f(p, id, cx)))
        };
        let mut items = Vec::new();
        if self.full.is_none() || self.a != Some(id) {
            let me = me.clone();
            let open = move |window: &mut Window, cx: &mut App| {
                me.update(cx, |p, cx| {
                    if p.a != Some(id) {
                        p.select_a(id, cx);
                    }
                    p.open_full(window, cx)
                })
            };
            items.push(Item::new("Full View", open).keys(if item.viewable() { "Space" } else { "Enter" }));
        } else {
            items.push(act("Close the Full View", |p, _, cx| {
                p.close_full(cx);
            }).keys("Esc"));
        }
        if self.a.is_some_and(|a| a != id) {
            let label = if self.b == Some(id) {
                "Stop Comparing"
            } else {
                "Compare with This"
            };
            items.push(
                act(label, |p, id, cx| p.select_b(id, cx)).keys("Ctrl+Click"),
            );
        }
        items.push(Item::separator());
        items.extend(self.mark_items(&[id], cx));
        items.push(Item::separator());
        items.push(act("Settings", |p, id, cx| {
            p.select_a(id, cx);
            p.set_mode(ViewMode::Manifest, cx)
        }));
        items.push(
            act("Paint Mask", |p, id, cx| {
                p.select_a(id, cx);
                p.set_mode(ViewMode::Mask, cx)
            })
            .enabled(item.viewable()),
        );
        if self.a == Some(id) && self.shows_pixels() {
            items.push(act("Fit to View", |p, _, cx| p.fit(cx)).keys("F"));
            items.push(act("Actual Size", |p, _, cx| p.actual_size(cx)).keys("1"));
        }
        if self.a == Some(id) && self.takes_overlays() {
            items.push(
                act("Guides and Scopes", |p, _, cx| p.toggle_overlays(cx))
                    .checked(overlay::shown())
                    .keys("G"),
            );
        }
        if item.media() == MediaKind::Image {
            items.push(Item::separator());
            for (ix, _) in crate::recipes::recipes().iter().enumerate() {
                let me = me.clone();
                items.push(Item::new(
                    format!("Recipe: {}", crate::recipes::title(ix)),
                    move |window, cx| me.update(cx, |p, cx| p.open_recipe(id, ix, window, cx)),
                ));
            }
        }
        items.push(Item::separator());
        items.push(act("Copy Image", |p, id, cx| p.copy_image(id, cx)).keys("Ctrl+C").enabled(item.viewable()));
        items.push(act("Copy File Path", |p, id, cx| crate::viewer::clipboard::copy_paths(&p.paths_of(&[id]), cx)).keys("Ctrl+Shift+C"));
        items.push(act("Save a Copy…", |p, id, cx| p.paths_of(&[id]).iter().for_each(|path| crate::opener::save_copy(path, cx))));
        items.push(act("Move to Folder…", |p, id, cx| p.send_to_folder(vec![id], true, cx)));
        items.extend(self.asset_items(&[id], cx));
        items.push(Item::separator());
        items.push(act("Show in Folder", |p, id, cx| p.show_in_folder(id, cx)));
        items.push(act("Open with System App", |p, id, cx| p.open_external(id, cx)).keys("O"));
        items.push(Item::separator());
        items.push(
            act("Delete…", |p, id, cx| p.ask_delete(id, cx)).keys("Del"),
        );
        items
    }

    /// Keep and Reject; the one that holds has a check, and a press takes it away.
    fn mark_items(&self, ids: &[ItemId], cx: &mut Context<Self>) -> Vec<Item> {
        let all = |mark| ids.iter().all(|id| self.item(*id).is_some_and(|i| i.mark == mark));
        [("Keep", OutputMark::Keep, "K"), ("Reject", OutputMark::Reject, "X")]
            .map(|(label, mark, keys)| {
                let (me, ids, on) = (cx.entity(), ids.to_vec(), all(Some(mark)));
                let put = move |_: &mut Window, cx: &mut App| me.update(cx, |p, cx| p.mark_these(&ids, (!on).then_some(mark), cx));
                Item::new(label, put).checked(on).keys(keys)
            })
            .into()
    }

    /// The menu of several chosen outputs: it says how many each row is about.
    pub(super) fn menu_of_many(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let ids: Vec<ItemId> = self.items.iter().map(|i| i.id).filter(|id| self.chosen.contains(id)).collect();
        let (me, n) = (cx.entity(), ids.len());
        let act = |label: String, f: fn(&mut Self, Vec<ItemId>, &mut Context<Self>)| {
            let (me, ids) = (me.clone(), ids.clone());
            Item::new(label, move |_, cx| me.update(cx, |p, cx| f(p, ids.clone(), cx)))
        };
        let mut items = Vec::new();
        if let [first, second] = ids[..] {
            let me = me.clone();
            items.push(Item::new("Compare These Two", move |_, cx| {
                me.update(cx, |p, cx| {
                    p.select_a(first, cx);
                    p.select_b(second, cx)
                })
            }));
            items.push(Item::separator());
        }
        items.extend(self.mark_items(&ids, cx));
        items.push(Item::separator());
        items.push(act(format!("Copy {n} File Paths"), |p, ids, cx| crate::viewer::clipboard::copy_paths(&p.paths_of(&ids), cx)).keys("Ctrl+Shift+C"));
        items.push(act(format!("Copy {n} to Folder…"), |p, ids, cx| p.send_to_folder(ids, false, cx)));
        items.push(act(format!("Move {n} to Folder…"), |p, ids, cx| p.send_to_folder(ids, true, cx)));
        items.extend(self.asset_items(&ids, cx));
        items.push(Item::separator());
        items.push(act(format!("Delete {n}…"), |p, ids, cx| p.ask_delete_many(ids, cx)).keys("Del"));
        items
    }

    /// The place of the Assets rows in both menus, after what copies and moves the files: "Save as Asset…" and
    /// "Add to Asset", with a separator before them. `ids`: the outputs the menu is about.
    fn asset_items(&self, ids: &[ItemId], cx: &mut Context<Self>) -> Vec<Item> {
        let mut items = vec![Item::separator()];
        items.extend(crate::assets_tab::from::menu(self.paths_of(ids), cx));
        // Comparing two: both at once, as one asset or two.
        if let (Some(a), Some(b)) = (self.a, self.b)
            && ids.len() == 1
            && (ids[0] == a || ids[0] == b)
        {
            let both = self.paths_of(&[a, b]);
            items.push(Item::new("Save Both as Assets…", move |window, cx| {
                crate::assets_tab::from::save(both.clone(), window, cx)
            }).icon(crate::pages::PageKind::Assets.icon()));
        }
        items
    }

    pub(super) fn copy_image(&mut self, id: ItemId, cx: &mut Context<Self>) {
        match self.item(id).filter(|i| i.viewable()).map(|i| i.path.clone()) {
            Some(path) => crate::viewer::clipboard::copy_image(&path, cx),
            None => self.say(Severity::Info, "Only a picture can be copied as one. Ctrl+Shift+C copies the file path.", cx),
        }
    }

    /// The row over the view while it shows something else than the output alone: what it shows (with the
    /// compare modes in a menu), what belongs to that, and the way back.
    pub(super) fn mode_row(&self, cx: &mut Context<Self>) -> Option<Div> {
        let comparing = self.b.is_some();
        if !comparing && self.mode == ViewMode::Single {
            return None;
        }
        let title = if comparing && self.mode != ViewMode::Mask {
            let me = cx.entity();
            let mode = self.mode;
            let modes = self.modes();
            self.button(menu_button("compare-mode", mode.label(), true, move || {
                let row = |m: &ViewMode| {
                    let (me, m) = (me.clone(), *m);
                    Item::new(m.label(), move |_, cx| me.update(cx, |p, cx| p.set_mode(m, cx))).checked(m == mode)
                };
                modes.iter().map(row).collect()
            }))
            .into_any_element()
        } else {
            div()
                .px(theme::px_space(tk::Space::S))
                .child(self.mode.label())
                .into_any_element()
        };
        let gain = (self.mode == ViewMode::Difference).then(|| {
            self.button(text_button("gain", format!("Gain {}", self.gain.label()), false, true))
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.cycle_gain(cx)))
        });
        let back = if comparing {
            "Stop comparing"
        } else {
            "Back to the output"
        };
        Some(
            div()
                .w_full()
                .flex_none()
                .flex()
                .items_center()
                .px(theme::px_space(tk::Space::Xs))
                .pb(theme::px_space(tk::Space::Xs))
                .child(title)
                .children(gain)
                .child(div().flex_1())
                .child(
                    self.button(icon_button("mode-close", Icon::Close, false, true))
                        .aria_label(back)
                        .tooltip(move |window, cx| Tooltip::new(format!("{back} (Esc)")).build(window, cx))
                        .on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| this.back_to_single(cx)),
                        ),
                ),
        )
    }

    /// The row that chooses the guides and the scopes, while they are on and the view can show them. The scopes
    /// read one picture, so they leave while two are compared or a mask is painted.
    pub(super) fn overlay_row(&self, cx: &mut Context<Self>) -> Option<Div> {
        if !overlay::shown() || !self.takes_overlays() {
            return None;
        }
        let single = self.mode == ViewMode::Single;
        Some(
            div()
                .w_full()
                .flex_none()
                .flex()
                .items_center()
                .px(theme::px_space(tk::Space::Xs))
                .pb(theme::px_space(tk::Space::Xs))
                .child(guides::button(cx))
                .children(single.then(|| scopes::button(cx)))
                .child(div().flex_1())
                .child(
                    self.button(icon_button("overlays-close", Icon::Close, false, true))
                        .aria_label("Hide guides and scopes")
                        .tooltip(|window, cx| {
                            Tooltip::new("Hide guides and scopes").build(window, cx)
                        })
                        .on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| this.toggle_overlays(cx)),
                        ),
                ),
        )
    }

    /// Whether the view shows something guides can lie over: a picture or a single video.
    pub(super) fn takes_overlays(&self) -> bool {
        let picture = !matches!(self.mode, ViewMode::Manifest | ViewMode::Onion);
        picture
            && self.media_pair().is_none()
            && self.selected(self.a).is_some_and(|i| {
                i.viewable() || (i.media() == MediaKind::Video && self.mode == ViewMode::Single)
            })
    }

    pub(super) fn toggle_overlays(&mut self, cx: &mut Context<Self>) {
        overlay::show(!overlay::shown());
        cx.notify();
    }

    /// The row under the view: the zoom controls of a picture, and the output's menu. A single clip,
    /// sound or mesh has none: its menu sits at the end of the player's control row.
    fn controls(&self, cx: &mut Context<Self>) -> Option<Div> {
        let item = self.selected(self.a)?;
        let id = item.id;
        let player = matches!(item.media(), MediaKind::Video | MediaKind::Audio | MediaKind::Mesh | MediaKind::Svg | MediaKind::Material | MediaKind::Splat) && !item.viewable();
        // A player (or a pair of players) carries the menu button at the end of its own control row.
        let same_b = self.selected(self.b).is_some_and(|b| b.media() == item.media() && !b.viewable());
        let shown = match self.b {
            None => self.mode == ViewMode::Single,
            // Two meshes, splats, drawings or materials have no view of their own to compare in.
            Some(_) => same_b && self.mode.needs_b() && !matches!(item.media(), MediaKind::Mesh | MediaKind::Svg | MediaKind::Material | MediaKind::Splat),
        };
        if player && shown && item.problem.is_none() {
            return None;
        }
        let row = div()
            .w_full()
            .flex_none()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .px(theme::px_space(tk::Space::Xs))
            .py(theme::px_space(tk::Space::Xs));
        let narrow = self.frame.get().size.width < theme::scaled(ZOOM_PERCENT_MIN);
        Some(
            row.children(self.zoom_buttons(!narrow, cx))
                .child(div().flex_1())
                .child(
                    self.button(icon_button("full-view", Icon::Fit, false, true))
                        .aria_label("Full View")
                        .tooltip(|window, cx| popup::tooltip("Full View (Space)", window, cx))
                        .on_click(cx.listener(|this, _: &ClickEvent, window, cx| this.open_full(window, cx))),
                )
                .child(self.more_button(id, cx)),
        )
    }

    /// The button of the output's menu.
    pub(super) fn more_button(&self, id: ItemId, cx: &mut Context<Self>) -> Stateful<Div> {
        self.button(icon_button("output-more", Icon::MoreVertical, false, true))
            .debug_selector(|| "output-more".into())
            .aria_label("More actions")
            .tooltip(|window, cx| popup::tooltip("More actions", window, cx))
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| popup::open(this.menu(id, cx), e.position(), window, cx)))
    }

    /// Fit, 100 %, smaller and larger, with the size between them when there is room; nothing when the view is no picture.
    pub(super) fn zoom_buttons(&self, percent: bool, cx: &mut Context<Self>) -> Option<Div> {
        (self.mode != ViewMode::Mask && self.shows_pixels()).then(|| {
            let fitted = self.xform == Xform::default();
            // The percentage is the first thing to go when the sidebar is narrow, so the menu button stays in reach.
            let percent = percent.then(|| self.zoom_percent().map_or(String::new(), |p| format!("{p} %")));
            div()
                .flex_none()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(self.button(text_button("fit", "Fit", fitted, true)).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.fit(cx))))
                .child(self.button(text_button("actual", "100 %", false, true)).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.actual_size(cx))))
                .child(
                    self.button(icon_button("zoom-out", Icon::Minus, false, true))
                        .aria_label("Zoom out")
                        .tooltip(|window, cx| popup::tooltip("Zoom out", window, cx))
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.zoom_by(1.0 / ZOOM_STEP, cx))),
                )
                .children(percent.map(|percent| {
                    div()
                        .min_w(theme::px_size(tk::Size::Control) * 1.5)
                        .text_center()
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .type_role(tk::TypeRole::Value)
                        .child(percent)
                }))
                .child(
                    self.button(icon_button("zoom-in", Icon::Plus, false, true))
                        .aria_label("Zoom in")
                        .tooltip(|window, cx| popup::tooltip("Zoom in", window, cx))
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.zoom_by(ZOOM_STEP, cx))),
                )
        })
    }

    /// A button of the viewer: the Tab key reaches it and a ring shows it, a click leaves the keyboard with the panel.
    pub(super) fn button(&self, button: Stateful<Div>) -> Stateful<Div> {
        let focus = self.focus.clone();
        button
            .tab_index(0)
            .key_context(ctx::OUTPUTS_BUTTON)
            .border_1()
            .border_color(gpui_kit::transparent_black())
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .on_mouse_down(MouseButton::Left, move |_, window, cx| {
                window.focus(&focus, cx);
                window.prevent_default();
            })
    }

    /// "New output" over the view, when a finished run did not take what the person is looking at away.
    pub(super) fn new_output_button(&self, cx: &mut Context<Self>) -> Option<Div> {
        self.new_output?;
        let button = icon_text_button("new-output", Icon::Gallery, "New output", true)
            .debug_selector(|| "new-output".into())
            .text_color(theme::color(tk::ColorRole::Foreground))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Popup);
        let button = self
            .button(button)
            .border_color(theme::color(tk::ColorRole::Accent))
            .tooltip(|window, cx| popup::tooltip("Show the output of the run that just finished", window, cx))
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.show_new_output(cx)));
        Some(div().absolute().top(theme::px_space(tk::Space::S)).left_0().right_0().flex().justify_center().child(button))
    }

    /// What is known of the selected output, inside the viewer's box: its name, then size, time, seed, length and
    /// models, then the prompt.
    fn facts(&self) -> Option<Div> {
        let item = self.selected(self.a)?;
        let mut about = format!("{}\n{}", item.name, item.path.display());
        if let Some(job) = &item.job {
            about.push_str(&format!("\nJob {job}"));
        }
        let about = SharedString::from(about);
        let name = div()
            .id("output-name")
            .w_full()
            .h(rows::height())
            .flex()
            .items_center()
            .px(theme::px_space(tk::Space::S))
            .tooltip(move |window, cx| popup::tooltip(about.clone(), window, cx))
            // The middle goes when it is too long: what tells two outputs apart is at the end.
            .child(div().flex_1().min_w_0().overflow_hidden().whitespace_nowrap().text_ellipsis_middle().child(item.name.clone()));
        let notes = div()
            .w_full()
            .flex()
            .flex_wrap()
            .gap_x(theme::px_space(tk::Space::S))
            .px(theme::px_space(tk::Space::S))
            .pb(theme::px_space(tk::Space::S))
            .children(facts_of(item).into_iter().map(rows::note));
        Some(
            div()
                .w_full()
                .flex_none()
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .child(name)
                .child(notes)
                .children(item.manifest().and_then(|m| manifest_diff::prompt(&m.graph)).map(prompt_line)),
        )
    }

    /// "Move graft_00012.png to the trash?" with its answers, until one is pressed.
    pub(super) fn confirm(&self, cx: &mut Context<Self>) -> Option<Div> {
        let (what, yes) = match self.confirm_delete.and_then(|id| self.item(id)) {
            // What Graft wrote beside it (its settings, a mesh's poster, a material's maps) goes too.
            Some(item) if item.manifest().is_some() => (format!("Move {} and the files saved with it to the trash?", item.name), "Delete".to_owned()),
            Some(item) => (format!("Move {} to the trash?", item.name), "Delete".to_owned()),
            None if self.confirm_many.is_empty() => return None,
            None => {
                let n = self.confirm_many.len();
                let kept = self.confirm_many.iter().filter(|id| self.item(**id).is_some_and(|i| i.mark == Some(OutputMark::Keep))).count();
                let hidden = self.confirm_many.iter().filter(|id| !self.visible().any(|(_, i)| i.id == **id)).count();
                let mut what = format!("Move {n} outputs and the files saved with them to the trash?");
                if kept > 0 {
                    what.push_str(&format!(" {kept} of them you marked Keep."));
                }
                if hidden > 0 {
                    what.push_str(&format!(" {hidden} of them the filter hides."));
                }
                (what, format!("Delete {n}"))
            }
        };
        // Of two that are compared, which one is said; both are a choice.
        let pair = self.confirm_delete.and(self.a.zip(self.b));
        let yes = match pair {
            Some((a, _)) => if self.confirm_delete == Some(a) { "Delete A".to_owned() } else { "Delete B".to_owned() },
            None => yes,
        };
        let both = pair.map(|(a, b)| {
            self.button(icon_text_button("delete-both", Icon::Trash, "Delete Both", true))
                .text_color(theme::color(tk::ColorRole::Error))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.delete(vec![a, b], cx)))
        });
        Some(
            div()
                .debug_selector(|| "delete-question".into())
                .flex_none()
                .mx(rows::inset())
                .my(theme::px_space(tk::Space::Xs))
                .p(theme::px_space(tk::Space::S))
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .child(what)
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(
                            self.button(icon_text_button("delete-yes", Icon::Trash, yes, true))
                                .tooltip(|window, cx| popup::tooltip("Delete (Enter)", window, cx))
                                .text_color(theme::color(tk::ColorRole::Error))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.confirm_it(cx);
                                })),
                        )
                        .children(both)
                        .child(self.button(text_button("delete-no", "Cancel", false, true)).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.keep_all(cx)))),
                ),
        )
    }

    /// Files are being copied or moved.
    pub(super) fn working_line(&self) -> Option<Div> {
        let text = self.working.clone()?;
        Some(div().flex_none().px(rows::inset()).py(theme::px_space(tk::Space::Xs)).child(rows::note(text)))
    }

    pub(super) fn notice_line(&self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let notice = self.notice.as_ref()?;
        let (glyph, ink) = match notice.severity {
            Severity::Info | Severity::Debug => (Icon::Info, tk::ColorRole::Muted),
            Severity::Warn => (Icon::Warning, tk::ColorRole::Warn),
            Severity::Error => (Icon::ErrorCircle, tk::ColorRole::Error),
        };
        Some(
            div()
                .id("notice")
                .w_full()
                .flex_none()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .px(rows::inset())
                .py(theme::px_space(tk::Space::Xs))
                .text_color(theme::color(ink))
                .cursor_pointer()
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.notice = None;
                    cx.notify();
                }))
                .child(icon(glyph, tk::Size::Icon, ink))
                .child(div().flex_1().min_w_0().child(notice.text.clone())),
        )
    }
}

/// A panel narrower than this shows the zoom buttons without the percentage between them.
const ZOOM_PERCENT_MIN: f32 = 280.0;

/// So many models are named under an output; Settings lists them all.
const MODELS_NAMED: usize = 3;

/// What a zoom button multiplies the zoom by.
const ZOOM_STEP: f32 = 1.25;

/// The local date and time of `time` as `2026-12-17 06:12`, as the Queue reads its times (a file made at 01:12 local
/// time is from that day, whatever the date in UTC).
pub(super) fn local_time(time: std::time::SystemTime) -> String {
    time_in(time, &jiff::tz::TimeZone::system())
}

fn time_in(time: std::time::SystemTime, zone: &jiff::tz::TimeZone) -> String {
    jiff::Timestamp::try_from(time).map_or_else(|_| graft_types::fs_util::date_label(time), |t| t.to_zoned_datetime(zone.clone()).strftime("%Y-%m-%d %H:%M").to_string())
}

/// The prompt under the facts: one line, all of it in the tooltip.
pub(super) fn prompt_line(prompt: String) -> Stateful<Div> {
    let line = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let all = SharedString::from(prompt);
    div()
        .id("output-prompt")
        .w_full()
        .px(theme::px_space(tk::Space::S))
        .pb(theme::px_space(tk::Space::S))
        .text_color(theme::color(tk::ColorRole::Muted))
        .type_role(tk::TypeRole::UiSmall)
        .truncate()
        .tooltip(move |window, cx| popup::tooltip(all.clone(), window, cx))
        .child(line)
}

/// The facts of an output the box shows under its name: size, file size, time, seed, length and models.
pub(super) fn facts_of(item: &super::item::OutputItem) -> Vec<String> {
    let mut facts = vec![item.dims_label(), size_label(item.bytes)];
    facts.extend(item.modified.map(local_time));
    if let Some(manifest) = item.manifest() {
        let mut seeds: Vec<u64> = manifest.seeds.values().copied().collect();
        seeds.sort_unstable();
        seeds.dedup();
        facts.extend(match seeds.as_slice() {
            [] => None,
            [one] => Some(format!("seed {one}")),
            [first, more @ ..] => Some(format!("seed {first} +{}", more.len())),
        });
    }
    facts.extend(item.duration_ms.map(|ms| format!("{:.1} s", ms as f64 / 1000.0)));
    if let Some(manifest) = item.manifest() {
        // By the file's name, without its folder and ending.
        let mut models: Vec<&str> = manifest.models.iter().map(|m| m.name.rsplit(['/', '\\']).next().unwrap_or(&m.name)).collect();
        models.sort_unstable();
        models.dedup();
        let named = models.iter().take(MODELS_NAMED).map(|m| m.strip_suffix(".safetensors").unwrap_or(m).to_owned());
        facts.extend(named);
        facts.extend(models.len().checked_sub(MODELS_NAMED).filter(|n| *n > 0).map(|n| format!("+{n} models")));
    }
    facts.retain(|f| !f.is_empty());
    facts
}

impl Render for OutputsPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (frame, view) = (self.frame.clone(), cx.entity_id());
        // The layout follows the panel's own size: when it changed, draw once more with the new one.
        let measure = canvas(
            move |bounds, window, _| {
                if frame.replace(bounds).size != bounds.size {
                    window.on_next_frame(move |_, cx| cx.notify(view));
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0();
        self.scale = window.scale_factor();
        // The view grew, or zoomed in.
        self.sharpen(cx);
        self.compact = self.frame.get().size.width
            < theme::px_size(tk::Size::PanelMinWidth) * COMPACT_PANEL_WIDTHS;
        // The full view has the keyboard and the picture: nothing is drawn twice.
        if self.full.is_some() {
            return div().id("outputs").size_full().bg(theme::color(tk::ColorRole::Surface)).child(measure);
        }
        let panel = Self::with_keys(rows::body(&self.focus).id("outputs").relative(), cx)
            // A thumbnail dropped back on the panel does nothing; a file from outside opens here.
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                let new: Vec<_> = paths
                    .paths()
                    .iter()
                    .filter(|p| !this.items.iter().any(|i| i.path == **p))
                    .cloned()
                    .collect();
                this.drop_paths(&new, cx);
            }))
            .child(measure);
        if self.items.is_empty() {
            return panel.child(self.body(window, cx));
        }
        let viewer = self.viewer(window, cx);
        // Until the panel has been measured (it was closed) the divider has nothing to share out.
        let measured = self.frame.get().size.height >= theme::px_size(tk::Size::OutputViewMin);
        // A mask takes the room of the thumbnails.
        let grid = if self.mode == ViewMode::Mask { None } else { self.grid(window, cx).filter(|_| measured) };
        let Some(grid) = grid else {
            return panel.child(div().flex_1().min_h_0().w_full().child(viewer));
        };
        panel.child(self.split_view(viewer, grid, cx))
    }
}

impl OutputsPanel {
    /// The keys of the panel and of the full view.
    pub(super) fn with_keys(root: Stateful<Div>, cx: &mut Context<Self>) -> Stateful<Div> {
        root.key_context(ctx::OUTPUTS)
            // The Menu key, or Shift+F10: what a right click on the selected output offers.
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                let key = e.keystroke.key.as_str();
                if (key == "menu" || (key == "f10" && e.keystroke.modifiers.shift))
                    && let Some(id) = this.a
                {
                    cx.stop_propagation();
                    popup::open(this.menu(id, cx), this.bounds.get().origin, window, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &PreviousOutput, _, cx| this.step_selection(Step::By(-1), cx)))
            .on_action(cx.listener(|this, _: &NextOutput, _, cx| this.step_selection(Step::By(1), cx)))
            .on_action(cx.listener(|this, _: &OutputAbove, _, cx| this.step_selection(Step::Rows(-1), cx)))
            .on_action(cx.listener(|this, _: &OutputBelow, _, cx| this.step_selection(Step::Rows(1), cx)))
            .on_action(cx.listener(|this, _: &PageUp, _, cx| this.step_selection(Step::Pages(-1), cx)))
            .on_action(cx.listener(|this, _: &PageDown, _, cx| this.step_selection(Step::Pages(1), cx)))
            .on_action(cx.listener(|this, _: &FirstOutput, _, cx| this.step_selection(Step::First, cx)))
            .on_action(cx.listener(|this, _: &LastOutput, _, cx| this.step_selection(Step::Last, cx)))
            .on_action(cx.listener(|this, _: &OpenOutput, _, cx| {
                if let Some(id) = this.a {
                    this.open_external(id, cx)
                }
            }))
            .on_action(cx.listener(|this, _: &ExtendLeft, _, cx| this.extend_selection(Step::By(-1), cx)))
            .on_action(cx.listener(|this, _: &ExtendRight, _, cx| this.extend_selection(Step::By(1), cx)))
            .on_action(cx.listener(|this, _: &ExtendUp, _, cx| this.extend_selection(Step::Rows(-1), cx)))
            .on_action(cx.listener(|this, _: &ExtendDown, _, cx| this.extend_selection(Step::Rows(1), cx)))
            .on_action(cx.listener(|this, _: &ExtendToFirst, _, cx| this.extend_selection(Step::First, cx)))
            .on_action(cx.listener(|this, _: &ExtendToLast, _, cx| this.extend_selection(Step::Last, cx)))
            .on_action(cx.listener(|this, _: &ChooseAll, _, cx| this.choose_all(cx)))
            .on_action(cx.listener(|this, _: &KeepOutput, _, cx| this.mark(Some(OutputMark::Keep), cx)))
            .on_action(cx.listener(|this, _: &RejectOutput, _, cx| this.mark(Some(OutputMark::Reject), cx)))
            .on_action(cx.listener(|this, _: &UnmarkOutput, _, cx| this.mark(None, cx)))
            .on_action(cx.listener(|this, _: &CopyImage, _, cx| match (this.chosen.is_empty(), this.a) {
                (true, Some(id)) => this.copy_image(id, cx),
                _ => this.copy_paths(cx),
            }))
            .on_action(cx.listener(|this, _: &CopyFilePath, _, cx| this.copy_paths(cx)))
            // Space plays what plays; a picture opens over the window, and closes there.
            .on_action(cx.listener(|this, _: &PlayPause, window, cx| {
                if this.asks() || this.play_pause(cx) {
                } else if !this.close_full(cx) {
                    this.open_full(window, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &Leave, _, cx| {
                if !this.escape(cx) {
                    cx.propagate()
                }
            }))
            .on_action(cx.listener(|this, _: &Confirm, window, cx| {
                if !this.confirm_it(cx) {
                    this.open_full(window, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &UndoEdit, _, cx| {
                if !this.undo(cx) {
                    cx.propagate()
                }
            }))
            .on_action(cx.listener(|this, _: &RedoEdit, _, cx| {
                if !this.redo(cx) {
                    cx.propagate()
                }
            }))
            .on_action(cx.listener(|this, _: &CycleViewMode, _, cx| this.cycle_mode(cx)))
            .on_action(cx.listener(|this, _: &FitOutput, _, cx| this.fit(cx)))
            .on_action(cx.listener(|this, _: &ActualSize, _, cx| this.actual_size(cx)))
            .on_action(cx.listener(|this, _: &ToggleGuides, _, cx| {
                if this.takes_overlays() {
                    this.toggle_overlays(cx)
                }
            }))
            .on_action(cx.listener(|this, _: &DeleteOutput, _, cx| {
                if !this.chosen.is_empty() {
                    let ids = this.targets();
                    this.ask_delete_many(ids, cx)
                } else if let Some(id) = this.a {
                    this.ask_delete(id, cx)
                }
            }))
            .on_action(cx.listener(|this, _: &BrushSmaller, _, cx| {
                this.mask_edit(|m| m.resize_brush(false), cx)
            }))
            .on_action(cx.listener(|this, _: &BrushLarger, _, cx| {
                this.mask_edit(|m| m.resize_brush(true), cx)
            }))
            .on_action(cx.listener(|this, _: &ToggleErase, _, cx| {
                this.mask_edit(|m| m.erase = !m.erase, cx)
            }))
    }

    fn copy_paths(&mut self, cx: &mut Context<Self>) {
        let ids = self.targets();
        if !ids.is_empty() {
            crate::viewer::clipboard::copy_paths(&self.paths_of(&ids), cx);
        }
    }

    /// One bordered box: the view, the row of controls, then what is known of the output.
    fn viewer(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let body = self.body(window, cx);
        let stage = div().relative().flex_1().min_h_0().w_full().bg(theme::color(tk::ColorRole::Canvas)).child(body).children(self.new_output_button(cx));
        div()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .children(self.mode_row(cx))
            .children(self.overlay_row(cx))
            .child(stage)
            .children(self.controls(cx))
            .children(self.confirm(cx))
            .children(self.working_line())
            .children(self.notice_line(cx))
            .children(self.facts().filter(|_| self.mode != ViewMode::Mask))
    }

    /// The viewer above the thumbnails with a divider between them: drag to move it, double click to reset.
    fn split_view(&self, viewer: Div, grid: AnyElement, cx: &mut Context<Self>) -> Stateful<Div> {
        let (me, area) = (cx.entity(), self.split_area.clone());
        let reset = (me.clone(), self.split.clone());
        let height = f32::from(self.frame.get().size.height).max(1.0);
        let first = px(height * self.split_at.unwrap_or(split::DEFAULT));
        let min_view = theme::px_size(tk::Size::OutputViewMin);
        let min_grid = theme::px_size(tk::Size::OutputGridMin);
        let inset = rows::inset();
        let group = v_resizable("outputs-split")
            .with_state(&self.split)
            .on_resize(move |_, _, cx| me.update(cx, |p, cx| p.split_moved(cx)))
            .child(
                resizable_panel()
                    .size(first)
                    .size_range(min_view..Pixels::MAX)
                    .child(div().size_full().px(inset).pt(theme::px_space(tk::Space::Xs)).pb(theme::px_space(tk::Space::Xs)).child(viewer)),
            )
            .child(resizable_panel().size_range(min_grid..Pixels::MAX).child(div().size_full().child(grid)));
        div()
            .id("outputs-split-area")
            .relative()
            .flex_1()
            .min_h_0()
            .w_full()
            .child(group)
            .child(
                canvas(
                    move |b, _, _| {
                        area.set(b);
                        b
                    },
                    move |area, _, window, _| {
                        // The divider's own handle takes the press, so a double click on it is heard here.
                        let (view, state) = (reset.0.clone(), reset.1.clone());
                        window.on_mouse_event(move |e: &MouseDownEvent, phase, _, cx| {
                            let first = state.read(cx).sizes().first().copied().unwrap_or_default();
                            let near = (e.position.y - (area.origin.y + first)).abs() < px(DIVIDER_GRAB) && area.contains(&e.position);
                            if phase.bubble() && e.button == MouseButton::Left && e.click_count == 2 && near {
                                view.update(cx, |p, cx| p.split_reset(cx));
                            }
                        });
                    },
                )
                .absolute()
                .inset_0(),
            )
    }
}
#[cfg(test)]
mod tests {
    use super::{facts_of, time_in};
    use crate::viewer::item;

    /// Times are local: 2026-12-16 23:12 UTC is the morning of the 17th seven hours east of Greenwich.
    #[test]
    fn the_time_is_the_local_one() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_797_462_720);
        let east = jiff::tz::TimeZone::fixed(jiff::tz::offset(7));
        assert_eq!(time_in(time, &jiff::tz::TimeZone::UTC), "2026-12-16 23:12");
        assert_eq!(time_in(time, &east), "2026-12-17 06:12");
    }

    #[test]
    fn the_box_lists_size_date_and_length_of_the_output() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-facts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("voice.wav");
        std::fs::write(&path, vec![0u8; 2500]).unwrap();
        let mut output = item::load_item(1, path, None);
        output.duration_ms = Some(2500);
        let facts = facts_of(&output);
        assert_eq!(facts[0], "2.5 kB");
        assert_eq!(facts[1].len(), 16, "date and time: {facts:?}");
        assert_eq!(facts[2], "2.5 s");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
