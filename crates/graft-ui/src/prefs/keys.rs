//! Preferences > Keyboard Shortcuts: every shortcut the app binds (`actions::SHORTCUTS`) grouped by
//! where it works, each rebindable (press Change, then the new keys), with conflicts shown, and the
//! keymap exported to or imported from a file. The keymap binds at the next start.

use gpui_kit::*;
use graft_tokens as tk;

use super::PrefsWindow;
use super::keymap;
use super::ui::{group, heading, note, text_button};
use crate::actions::{SHORTCUTS, ctx, keys_text};
use crate::theme::{self, StyledExt};

fn place(context: Option<&str>) -> &'static str {
    match context {
        None | Some(ctx::SHELL) => "Anywhere in the window",
        Some(ctx::CANVAS) => "On the canvas",
        Some(ctx::CANVAS_KEYS) => "On the canvas, outside text fields",
        Some(_) => "In a panel",
    }
}

impl PrefsWindow {
    /// Called for every key press in the window while a row records: binds it, or cancels on Escape.
    pub(super) fn record_key(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        let Some(i) = self.key_recording else { return };
        cx.stop_propagation();
        if event.keystroke.key == "escape" && !event.keystroke.modifiers.modified() {
            self.key_recording = None;
            cx.notify();
            return;
        }
        let Some(keys) = keymap::from_keystroke(&event.keystroke) else {
            return;
        };
        self.key_recording = None;
        self.set_key(i, &keys, cx);
    }

    fn set_key(&mut self, i: usize, keys: &str, cx: &mut Context<Self>) {
        let s = &SHORTCUTS[i];
        match keymap::set(s, keys) {
            Ok(()) => {
                let clash = keymap::conflicts(i);
                if clash.is_empty() {
                    self.say(
                        format!(
                            "{}: {}. Applies at the next start.",
                            s.label,
                            if keys.is_empty() {
                                "unbound".into()
                            } else {
                                keys_text(keys)
                            }
                        ),
                        tk::ColorRole::Ok,
                        cx,
                    );
                } else {
                    self.say(
                        format!("{} now shares its keys with {}.", s.label, clash.join(", ")),
                        tk::ColorRole::Warn,
                        cx,
                    );
                }
            }
            Err(e) => self.say(e, tk::ColorRole::Error, cx),
        }
        cx.notify();
    }

    fn export_keymap(&mut self, cx: &mut Context<Self>) {
        let dir = keymap::file()
            .and_then(|f| f.parent().map(|p| p.to_path_buf()))
            .unwrap_or_default();
        let picked = cx.prompt_for_new_path(&dir, Some("graft-keymap.json"));
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(path))) = picked.await else {
                return;
            };
            this.update(cx, |this, cx| match keymap::export(&path) {
                Ok(()) => this.say(
                    format!("Exported to {}.", path.display()),
                    tk::ColorRole::Ok,
                    cx,
                ),
                Err(e) => this.say(e, tk::ColorRole::Error, cx),
            })
            .ok();
        })
        .detach();
    }

    fn import_keymap(&mut self, cx: &mut Context<Self>) {
        let picked = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Import".into()),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            this.update(cx, |this, cx| match keymap::import(&path) {
                Ok(n) => this.say(
                    format!(
                        "Imported {n} changed shortcut{}. Applies at the next start.",
                        if n == 1 { "" } else { "s" }
                    ),
                    tk::ColorRole::Ok,
                    cx,
                ),
                Err(e) => this.say(e, tk::ColorRole::Error, cx),
            })
            .ok();
        })
        .detach();
    }

    pub(super) fn keys_page(&mut self, cx: &mut Context<Self>) -> Div {
        let tools = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                text_button("prefs-keys-export", "Export…", false, true)
                    .on_click(cx.listener(|this, _, _, cx| this.export_keymap(cx))),
            )
            .child(
                text_button("prefs-keys-import", "Import…", false, true)
                    .on_click(cx.listener(|this, _, _, cx| this.import_keymap(cx))),
            )
            .child(
                text_button(
                    "prefs-keys-reset",
                    "Reset all",
                    false,
                    keymap::any_changed(),
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    match keymap::reset_all() {
                        Ok(()) => this.say(
                            "Every shortcut is back to its default. Applies at the next start.",
                            tk::ColorRole::Ok,
                            cx,
                        ),
                        Err(e) => this.say(e, tk::ColorRole::Error, cx),
                    }
                })),
            );
        let mut page = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Keyboard Shortcuts", "Press Change, then the new keys; Esc cancels. A changed shortcut binds at the next start."))
            .child(tools);
        let mut places: Vec<&'static str> = Vec::new();
        for s in SHORTCUTS.iter() {
            let p = place(s.context);
            if !places.contains(&p) {
                places.push(p);
            }
        }
        for p in places {
            let mut g = group(p);
            for (i, s) in SHORTCUTS
                .iter()
                .enumerate()
                .filter(|(_, s)| place(s.context) == p)
            {
                let keys = keymap::effective(s);
                let recording = self.key_recording == Some(i);
                let shown = if recording {
                    "Press the new keys…".to_owned()
                } else if keys.is_empty() {
                    "Unbound".to_owned()
                } else {
                    keys_text(&keys)
                };
                let clash = keymap::conflicts(i);
                let changed = keymap::is_changed(s);
                let ink = if recording {
                    tk::ColorRole::Foreground
                } else if keys.is_empty() {
                    tk::ColorRole::Faint
                } else {
                    tk::ColorRole::Muted
                };
                g = g.child(
                    div()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(theme::px_space(tk::Space::S))
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .type_role(tk::TypeRole::Ui)
                                        .child(s.label),
                                )
                                .child(
                                    div()
                                        .flex_none()
                                        .type_role(tk::TypeRole::Value)
                                        .text_color(theme::color(ink))
                                        .child(shown),
                                )
                                .child(
                                    text_button(
                                        ("prefs-key-change", i),
                                        if recording { "Cancel" } else { "Change" },
                                        recording,
                                        true,
                                    )
                                    .on_click(cx.listener(
                                        move |this, _, window, cx| {
                                            this.key_recording = if this.key_recording == Some(i) {
                                                None
                                            } else {
                                                Some(i)
                                            };
                                            window.focus(&this.focus_handle(), cx);
                                            cx.notify();
                                        },
                                    )),
                                )
                                .child(
                                    text_button(
                                        ("prefs-key-clear", i),
                                        "Unbind",
                                        false,
                                        !keys.is_empty(),
                                    )
                                    .on_click(
                                        cx.listener(move |this, _, _, cx| this.set_key(i, "", cx)),
                                    ),
                                )
                                .child(
                                    text_button(("prefs-key-reset", i), "Reset", false, changed)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.set_key(i, SHORTCUTS[i].keys, cx)
                                        })),
                                ),
                        )
                        .children((!clash.is_empty()).then(|| {
                            note(
                                format!("Same keys as {}.", clash.join(", ")),
                                tk::ColorRole::Warn,
                            )
                        })),
                );
            }
            page = page.child(g);
        }
        page
    }
}
