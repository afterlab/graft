//! The panel's frame, top to bottom: the selected output, its name and everyday actions, then the
//! thumbnails. What is for now and then sits in menus; comparing, the settings, the mask painter and the
//! guides and scopes each add one row over the view while they are on.

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_tokens as tk;

use super::item::ItemId;
use super::keys::*;
use super::panel::{OutputsPanel, ViewMode};
use super::route::MediaKind;
use super::ui::{icon_text_button, menu_button, text_button};
use super::{guides, overlay, scopes};
use crate::actions::ctx;
use crate::bridge::Severity;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::popup::{self, Item};
use crate::rows;
use crate::theme;
use graft_types::fs_util::size_label;

/// A panel narrower than this many minimum panel widths stacks the two sides of a comparison.
const COMPACT_PANEL_WIDTHS: f32 = 2.2;
/// The selected output takes at most this share of the panel's height.
const VIEW_SHARE: f32 = 0.55;

impl OutputsPanel {
    /// The region header's "..." menu: what is about the whole list.
    pub fn header_actions(panel: &Entity<Self>) -> Vec<AnyElement> {
        let panel = panel.clone();
        vec![
            icon_button("outputs-more", Icon::More, false, true)
                .aria_label("More")
                .tooltip(|window, cx| popup::tooltip("More", window, cx))
                .on_click(move |e, window, cx| {
                    let (open, refresh, folder) = (panel.clone(), panel.clone(), panel.clone());
                    let dir = panel.read(cx).outputs_dir.clone();
                    let items = vec![
                        Item::new("Open Files…", move |_, cx| {
                            open.update(cx, |p, cx| p.open_dialog(cx))
                        }),
                        Item::new("Show Outputs Folder", move |_, cx| {
                            if let Some(dir) = folder.read(cx).outputs_dir.clone() {
                                cx.open_with_system(&dir);
                            }
                        })
                        .enabled(dir.is_some()),
                        Item::new("Refresh", move |_, cx| {
                            refresh.update(cx, |p, cx| p.refresh(cx))
                        }),
                    ];
                    popup::open(items, e.position(), window, cx);
                })
                .into_any_element(),
        ]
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
        items.push(
            act("Restore Graph", |p, id, cx| p.restore_graph(id, cx)).enabled(item.graph.is_some()),
        );
        let seeds = item.manifest().map(|m| &m.seeds).filter(|s| !s.is_empty());
        for (node, seed) in seeds.into_iter().flatten() {
            let (me, node_id, seed) = (me.clone(), node.clone(), *seed);
            let label = format!("Reuse Seed {seed} ({})", item.node_title(node));
            items.push(Item::new(label, move |_, cx| {
                me.update(cx, |p, cx| p.reuse_seed(id, node_id.clone(), seed, cx))
            }));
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
            menu_button("compare-mode", mode.label(), true)
                .on_click(move |e, window, cx| {
                    let items = ViewMode::ALL
                        .into_iter()
                        .filter(|m| *m != ViewMode::Mask)
                        .map(|m| {
                            let me = me.clone();
                            Item::new(m.label(), move |_, cx| {
                                me.update(cx, |p, cx| p.set_mode(m, cx))
                            })
                            .checked(m == mode)
                        })
                        .collect();
                    popup::open(items, e.position(), window, cx);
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

    /// The selected output's name and size, then its everyday actions.
    fn info(&self, cx: &mut Context<Self>) -> Option<Div> {
        let item = self.selected(self.a)?;
        let id = item.id;
        let facts: Vec<String> = [item.dims_label(), size_label(item.bytes)]
            .into_iter()
            .filter(|f| !f.is_empty())
            .collect();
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
            .gap(theme::px_space(tk::Space::S))
            .px(rows::inset())
            .tooltip(move |window, cx| popup::tooltip(about.clone(), window, cx))
            .child(rows::name(item.name.clone()))
            .child(rows::note(facts.join("  ")));
        let words = self.frame.get().size.width >= theme::px_size(tk::Size::OutputLabelsMin);
        let action = |id: &'static str, glyph: Icon, label: &'static str| {
            if words {
                return icon_text_button(id, glyph, label, true);
            }
            icon_button(id, glyph, false, true)
                .aria_label(label)
                .tooltip(move |window, cx| popup::tooltip(label, window, cx))
        };
        let mut actions = div()
            .w_full()
            .flex()
            .items_center()
            .pl(theme::px_space(tk::Space::Xs))
            .pr(theme::px_space(tk::Space::Xs));
        if item.graph.is_some() {
            actions = actions.child(action("restore", Icon::Graph, "Restore graph").on_click(
                cx.listener(move |this, _: &ClickEvent, _, cx| this.restore_graph(id, cx)),
            ));
        }
        // One seed: the button reuses it. Several: they are in a menu, by the node that used them.
        let seeds: Vec<(String, u64, String)> = item
            .manifest()
            .map(|m| {
                m.seeds
                    .iter()
                    .map(|(node, seed)| (node.clone(), *seed, item.node_title(node)))
                    .collect()
            })
            .unwrap_or_default();
        if !seeds.is_empty() {
            let me = cx.entity();
            actions = actions.child(action("seed", Icon::Undo, "Reuse seed").on_click(
                move |e, window, cx| match seeds.as_slice() {
                    [(node, seed, _)] => {
                        me.update(cx, |p, cx| p.reuse_seed(id, node.clone(), *seed, cx))
                    }
                    _ => {
                        let items = seeds
                            .iter()
                            .map(|(node, seed, title)| {
                                let (me, node, seed) = (me.clone(), node.clone(), *seed);
                                Item::new(format!("{seed} ({title})"), move |_, cx| {
                                    me.update(cx, |p, cx| p.reuse_seed(id, node.clone(), seed, cx))
                                })
                            })
                            .collect();
                        popup::open(items, e.position(), window, cx);
                    }
                },
            ));
        }
        let actions = actions
            .child(div().flex_1())
            .child(
                icon_button("reveal", Icon::FolderOpen, false, true)
                    .aria_label("Show in folder")
                    .tooltip(|window, cx| Tooltip::new("Show in folder").build(window, cx))
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| this.show_in_folder(id, cx)),
                    ),
            )
            .child(
                icon_button("output-more", Icon::More, false, true)
                    .aria_label("More actions")
                    .tooltip(|window, cx| popup::tooltip("More actions", window, cx))
                    .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                        popup::open(this.menu(id, cx), e.position(), window, cx)
                    })),
            );
        Some(
            div()
                .w_full()
                .flex_none()
                .pt(theme::px_space(tk::Space::Xs))
                .child(name)
                .child(actions),
        )
    }

    /// "Delete graft_00012.png?" with its two answers, under the actions until one is pressed.
    fn confirm(&self, cx: &mut Context<Self>) -> Option<Div> {
        let id = self.confirm_delete?;
        let item = self.item(id)?;
        let what = match item.manifest() {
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

    /// The view's height: a square of the panel's width, within the share it may take of the height. The
    /// view keeps it from one output to the next, so the thumbnails under it stay where they are.
    fn view_height(&self) -> Pixels {
        let panel = self.frame.get().size;
        panel
            .width
            .min(panel.height * VIEW_SHARE)
            .max(theme::px_size(tk::Size::OutputViewMin))
    }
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
        let height = self.view_height();
        panel
            .children(self.mode_row(cx))
            .children(self.overlay_row(cx))
            .child(
                div()
                    .w_full()
                    .h(height)
                    .flex_none()
                    .bg(theme::color(tk::ColorRole::Canvas))
                    .child(self.body(cx)),
            )
            .children(self.info(cx))
            .children(self.confirm(cx))
            .children(self.notice_line(cx))
            .children(self.grid(window, cx))
    }
}