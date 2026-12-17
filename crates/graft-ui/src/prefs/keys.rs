//! Preferences > Keyboard Shortcuts: every shortcut the app binds (`actions::SHORTCUTS`) grouped by
//! where it works, each rebindable (press Change, then the new keys), with conflicts shown, and the
//! keymap exported to or imported from a file. A change binds at once (`actions::rebind`).

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::*;
use graft_tokens as tk;

use super::PrefsWindow;
use super::keymap;
use super::rows::{Row, section, small};
use crate::actions::{SHORTCUTS, ctx, keys_text};
use crate::theme::StyledExt;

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
        if let Err(e) = keymap::set(&SHORTCUTS[i], keys) {
            self.say(format!("key-{i}"), e, tk::ColorRole::Error, cx);
        }
        crate::actions::rebind(cx);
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
                    "keymap",
                    format!("Exported to {}.", path.display()),
                    tk::ColorRole::Ok,
                    cx,
                ),
                Err(e) => this.say("keymap", e, tk::ColorRole::Error, cx),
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
                Ok(n) => {
                    crate::actions::rebind(cx);
                    this.say(
                        "keymap",
                        format!("Imported {n} changed shortcut{}.", if n == 1 { "" } else { "s" }),
                        tk::ColorRole::Ok,
                        cx,
                    )
                }
                Err(e) => this.say("keymap", e, tk::ColorRole::Error, cx),
            })
            .ok();
        })
        .detach();
    }

    fn reset_keymap(&mut self, cx: &mut Context<Self>) {
        match keymap::reset_all() {
            Ok(()) => {
                crate::actions::rebind(cx);
                self.say("keymap", "Every shortcut is back to its default.", tk::ColorRole::Ok, cx)
            }
            Err(e) => self.say("keymap", e, tk::ColorRole::Error, cx),
        }
    }

    pub(super) fn keys_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let file = self
            .row("keymap", "Keymap", "All your changes as one file, to keep or to share.", cx)
            .words("shortcuts keys hotkeys export import reset")
            .button("Export…", true, |this, _, cx| this.export_keymap(cx))
            .button("Import…", true, |this, _, cx| this.import_keymap(cx))
            .button("Reset All", keymap::any_changed(), |this, _, cx| this.reset_keymap(cx));
        let mut sections = vec![section("Keymap", [file])];
        let mut places: Vec<&'static str> = Vec::new();
        for s in SHORTCUTS.iter() {
            let p = place(s.context);
            if !places.contains(&p) {
                places.push(p);
            }
        }
        for p in places {
            let here = SHORTCUTS.iter().enumerate().filter(|(_, s)| place(s.context) == p);
            sections.push(section(p, here.map(|(i, _)| self.key_row(i, cx))));
        }
        sections
    }

    fn key_row(&self, i: usize, cx: &Context<Self>) -> Row {
        let s = &SHORTCUTS[i];
        let keys = keymap::effective(s);
        let recording = self.key_recording == Some(i);
        let (shown, ink) = if recording {
            ("Press the new keys, or Esc".to_owned(), tk::ColorRole::Foreground)
        } else if keys.is_empty() {
            ("No keys".to_owned(), tk::ColorRole::Faint)
        } else {
            (keys_text(&keys), tk::ColorRole::Muted)
        };
        let text = shown.clone();
        let row = self
            .row(format!("key-{i}"), s.label, "", cx)
            .words(format!("shortcut {shown}"))
            .control(move |_, _| small(text.clone(), ink).type_role(tk::TypeRole::Value).into_any_element())
            .button(if recording { "Cancel" } else { "Change" }, true, move |this, window, cx| {
                this.key_recording = (this.key_recording != Some(i)).then_some(i);
                window.focus(&this.focus, cx);
                cx.notify();
            });
        let row = match keys.is_empty() {
            true => row,
            false => row.button("Remove", true, move |this, _, cx| this.set_key(i, "", cx)),
        };
        let row = match keymap::is_changed(s) {
            true => row.button("Reset", true, move |this, _, cx| this.set_key(i, SHORTCUTS[i].keys, cx)),
            false => row,
        };
        // Only a changed keymap has any.
        let clash = if keymap::any_changed() { keymap::conflicts(i) } else { Vec::new() };
        match clash.is_empty() {
            true => row,
            false => row.note(format!("Same keys as {}.", clash.join(", ")), tk::ColorRole::Warn),
        }
    }
}
