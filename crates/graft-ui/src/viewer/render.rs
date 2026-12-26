//! The panel's frame, top to bottom: the selected output, its name and everyday actions, then the
//! thumbnails. What is for now and then sits in menus; comparing, the settings, the mask painter and the
//! guides and scopes each add one row over the view while they are on.

use gpui_kit::component::resizable::{resizable_panel, v_resizable};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_tokens as tk;

use super::item::ItemId;
use super::keys::*;
use super::panel::{OutputsPanel, ViewMode};
use super::route::{Group, MediaKind};
use super::split;
use super::ui::{icon_text_button, menu_button, text_button};
use super::surface::Xform;
use super::{guides, overlay, scopes};
use crate::actions::ctx;
use crate::bridge::Severity;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::popup::{self, Item};
use crate::rows;
use crate::theme::{self, StyledExt};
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

    /// Open Files, Refresh and the kind filter: what is about the whole list.
    fn list_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let me = cx.entity();
        let (open, refresh) = (me.clone(), me.clone());
        let mut items = vec![
            Item::new("Open Files…", move |_, cx| open.update(cx, |p, cx| p.open_dialog(cx))),
            Item::new("Refresh", move |_, cx| refresh.update(cx, |p, cx| p.refresh(cx))),
        ];
        let groups = self.groups();
        if groups.len() > 1 || self.filter.is_some() {
            items.push(Item::separator());
            let on = self.filter;
            let row = |label: &'static str, pick: Option<Group>| {
                let me = me.clone();
                Item::new(label, move |_, cx| {
                    me.update(cx, |p, cx| {
                        p.filter = pick;
                        cx.notify();
                    })
                })
                .checked(on == pick)
            };
            items.push(row("All Outputs", None));
            items.extend(groups.iter().map(|g| row(g.label(), Some(*g))));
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
        let me = cx.entity();
        let act = |label: &'static str, f: fn(&mut Self, ItemId, &mut Context<Self>)| {
            let me = me.clone();
            Item::new(label, move |_, cx| me.update(cx, |p, cx| f(p, id, cx)))
        };
        let mut items = Vec::new();
        if self.a.is_some_and(|a| a != id) {
            let label = if self.b == Some(id) {
                "Stop Comparing"
            } else {
                "Compare with This"
            };
            items.push(
                act(label, |p, id, cx| {
                    p.user_picked = true;
                    p.select_b(id, cx)
                })
                .keys("Ctrl+Click"),
            );
            items.push(Item::separator());
        }
        items.push(act("Settings", |p, id, cx| {
            p.user_picked = true;
            p.select_a(id, cx);
            p.set_mode(ViewMode::Manifest, cx)
        }));
        items.push(Item::separator());
        items.push(
            act("Paint Mask", |p, id, cx| {
                p.user_picked = true;
                p.select_a(id, cx);
                p.set_mode(ViewMode::Mask, cx)
            })
            .enabled(item.viewable()),
        );
        if self.a == Some(id) && item.viewable() {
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
        items.push(act("Show in Folder", |p, id, cx| p.show_in_folder(id, cx)));
        items.push(act("Open with System App", |p, id, cx| {
            p.open_external(id, cx)
        }));
        items.push(Item::separator());
        items.push(
            act("Delete…", |p, id, cx| {
                p.confirm_delete = Some(id);
                cx.notify();
            })
            .keys("Del"),
        );
        items
    }

    /// The row over the view while it shows something else than the output alone: what it shows (with the
    /// compare modes in a menu), what belongs to that, and the way back.
    fn mode_row(&self, cx: &mut Context<Self>) -> Option<Div> {
        let comparing = self.b.is_some();
        if !comparing && self.mode == ViewMode::Single {
            return None;
        }
        let title = if comparing && self.mode != ViewMode::Mask {
            let me = cx.entity();
            let mode = self.mode;
            menu_button("compare-mode", mode.label(), true, move || {
                ViewMode::ALL
                    .into_iter()
                    .filter(|m| *m != ViewMode::Mask)
                    .map(|m| {
                        let me = me.clone();
                        Item::new(m.label(), move |_, cx| {
                            me.update(cx, |p, cx| p.set_mode(m, cx))
                        })
                        .checked(m == mode)
                    })
                    .collect()
            })
            .into_any_element()
        } else {
            div()
                .px(theme::px_space(tk::Space::S))
                .child(self.mode.label())
                .into_any_element()
        };
        let gain = (self.mode == ViewMode::Difference).then(|| {
            text_button("gain", format!("Gain {}", self.gain.label()), false, true)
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
                    icon_button("mode-close", Icon::Close, false, true)
                        .aria_label(back)
                        .tooltip(move |window, cx| Tooltip::new(back).build(window, cx))
                        .on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| this.back_to_single(cx)),
                        ),
                ),
        )
    }

    /// The row that chooses the guides and the scopes, while they are on and the view can show them. The scopes
    /// read one picture, so they leave while two are compared or a mask is painted.
    fn overlay_row(&self, cx: &mut Context<Self>) -> Option<Div> {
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
                    icon_button("overlays-close", Icon::Close, false, true)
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
        let mut row = div()
            .w_full()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .px(theme::px_space(tk::Space::Xs))
            .py(theme::px_space(tk::Space::Xs));
        if self.mode == ViewMode::Single && self.b.is_none() && item.viewable() {
            let fitted = self.xform == Xform::default();
            // The percentage is the first thing to go when the sidebar is narrow, so the menu button stays in reach.
            let percent = self.zoom_percent().map_or(String::new(), |p| format!("{p} %"));
            let percent = (self.frame.get().size.width >= px(ZOOM_PERCENT_MIN)).then_some(percent);
            row = row
                .child(text_button("fit", "Fit", fitted, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.fit(cx))))
                .child(text_button("actual", "100 %", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.actual_size(cx))))
                .child(
                    icon_button("zoom-out", Icon::Minus, false, true)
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
                    icon_button("zoom-in", Icon::Plus, false, true)
                        .aria_label("Zoom in")
                        .tooltip(|window, cx| popup::tooltip("Zoom in", window, cx))
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.zoom_by(ZOOM_STEP, cx))),
                );
        }
        Some(
            row.child(div().flex_1()).child(
                icon_button("output-more", Icon::MoreVertical, false, true)
                    .aria_label("More actions")
                    .tooltip(|window, cx| popup::tooltip("More actions", window, cx))
                    .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                        popup::open(this.menu(id, cx), e.position(), window, cx)
                    })),
            ),
        )
    }

    /// What is known of the selected output, inside the viewer's box: its name, then size, date, seed, length.
    fn facts(&self) -> Option<Div> {
        let item = self.selected(self.a)?;
        let mut about = item.path.display().to_string();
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
            .child(rows::name(item.name.clone()));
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
                .child(notes),
        )
    }

    /// "Delete graft_00012.png?" with its two answers, under the actions until one is pressed.
    fn confirm(&self, cx: &mut Context<Self>) -> Option<Div> {
        let id = self.confirm_delete?;
        let item = self.item(id)?;
        let what = match item.manifest() {
            // Its poster, and an OBJ's material and textures, go too.
            Some(_) if matches!(item.media(), MediaKind::Mesh | MediaKind::Material | MediaKind::Splat) => format!("Delete {} and the files saved with it?", item.name),
            Some(_) => format!("Delete {} and its manifest?", item.name),
            None => format!("Delete {}?", item.name),
        };
        Some(
            div()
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
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(
                            icon_text_button("delete-yes", Icon::Trash, "Delete", true)
                                .text_color(theme::color(tk::ColorRole::Error))
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.delete(id, cx)
                                })),
                        )
                        .child(text_button("delete-no", "Cancel", false, true).on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.confirm_delete = None;
                                cx.notify();
                            }),
                        )),
                ),
        )
    }

    fn notice_line(&self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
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
const ZOOM_PERCENT_MIN: f32 = 260.0;

/// What a zoom button multiplies the zoom by.
const ZOOM_STEP: f32 = 1.25;

/// The local date of `time` as `2026-12-17`, as the Queue reads its times (a file made at 01:12 local
/// time is from that day, whatever the date in UTC).
fn local_date(time: std::time::SystemTime) -> String {
    date_in(time, &jiff::tz::TimeZone::system())
}

fn date_in(time: std::time::SystemTime, zone: &jiff::tz::TimeZone) -> String {
    jiff::Timestamp::try_from(time).map_or_else(|_| graft_types::fs_util::date_label(time), |t| t.to_zoned_datetime(zone.clone()).strftime("%Y-%m-%d").to_string())
}

/// The facts of an output the box shows under its name: size, file size, date, seed and length.
fn facts_of(item: &super::item::OutputItem) -> Vec<String> {
    let mut facts = vec![item.dims_label(), size_label(item.bytes)];
    facts.extend(item.modified.map(local_date));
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
        self.compact = self.frame.get().size.width
            < theme::px_size(tk::Size::PanelMinWidth) * COMPACT_PANEL_WIDTHS;
        let panel = rows::body(&self.focus)
            .id("outputs")
            .relative()
            .key_context(ctx::OUTPUTS)
            .on_action(cx.listener(|this, _: &PreviousOutput, _, cx| this.step_selection(-1, cx)))
            .on_action(cx.listener(|this, _: &NextOutput, _, cx| this.step_selection(1, cx)))
            .on_action(cx.listener(|this, _: &CycleViewMode, _, cx| this.cycle_mode(cx)))
            .on_action(cx.listener(|this, _: &FitOutput, _, cx| this.fit(cx)))
            .on_action(cx.listener(|this, _: &ActualSize, _, cx| this.actual_size(cx)))
            .on_action(cx.listener(|this, _: &ToggleGuides, _, cx| {
                if this.takes_overlays() {
                    this.toggle_overlays(cx)
                }
            }))
            .on_action(cx.listener(|this, _: &DeleteOutput, _, cx| {
                this.confirm_delete = this.a;
                cx.notify();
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
            return panel.child(self.body(cx));
        }
        let viewer = self.viewer(cx);
        // Until the panel has been measured (it was closed) the divider has nothing to share out.
        let measured = self.frame.get().size.height >= theme::px_size(tk::Size::OutputViewMin);
        let grid = self.grid(window, cx).filter(|_| measured);
        let Some(grid) = grid else {
            return panel.child(div().flex_1().min_h_0().w_full().child(viewer));
        };
        panel.child(self.split_view(viewer, grid, cx))
    }
}

impl OutputsPanel {
    /// One bordered box: the view, the row of controls, then what is known of the output.
    fn viewer(&mut self, cx: &mut Context<Self>) -> Div {
        let stage = div().flex_1().min_h_0().w_full().bg(theme::color(tk::ColorRole::Canvas)).child(self.body(cx));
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
            .children(self.notice_line(cx))
            .children(self.facts())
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
    use super::{date_in, facts_of};
    use crate::viewer::item;

    /// Dates are the local day: 2026-12-16 23:12 UTC is the 17th seven hours east of Greenwich.
    #[test]
    fn the_date_is_the_local_day() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_797_462_720);
        let east = jiff::tz::TimeZone::fixed(jiff::tz::offset(7));
        assert_eq!(date_in(time, &jiff::tz::TimeZone::UTC), "2026-12-16");
        assert_eq!(date_in(time, &east), "2026-12-17");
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
        assert_eq!(facts[1].len(), 10, "a date: {facts:?}");
        assert_eq!(facts[2], "2.5 s");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
