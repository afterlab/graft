//! Help > Find an Action… (Ctrl+K): every menu item, every recent workflow and every setting in one list that is searched
//! by typing. An item does what its menu does; a setting opens Preferences at it. What cannot be used now is grey, as in
//! the menus.

use gpui_kit::*;
use graft_tokens as tk;

use super::Shell;
use crate::actions::{FindAction, SHORTCUTS, action_shortcut};
use crate::pick_list::{Item, PickList};
use crate::prefs::{Page, SETTINGS};
use crate::theme;

/// What a row of the list does.
enum Goal {
    Do(Box<dyn Action>),
    Setting(Page, &'static str),
}

pub(super) struct Entry {
    pub(super) label: String,
    /// The menu it is in, that it is on, its keys: what stands at the right.
    detail: Vec<String>,
    words: String,
    enabled: bool,
    goal: Goal,
}

impl Entry {
    fn item(&self) -> Item {
        let page = match &self.goal {
            Goal::Do(action) => crate::pages::PageKind::opened_by(action.as_ref()),
            Goal::Setting(..) => None,
        };
        let item = Item::new(self.label.clone());
        let item = match page {
            Some(page) => item.page(page.icon()),
            None => item,
        };
        item.detail(self.detail.join("  "))
            .words(self.words.clone())
            .enabled(self.enabled)
    }
}

impl Shell {
    pub(super) fn entries(&self, cx: &App) -> Vec<Entry> {
        let mut entries = Vec::new();
        let menus = crate::menus::menus(self.start.read(cx).recent(), self.run_state(cx));
        for menu in menus {
            self.add_menu(menu, None, &mut entries, cx);
        }
        let add = crate::actions::AddAsset;
        entries.push(Entry {
            label: "Add Asset…".into(),
            detail: vec!["Assets".into()],
            words: "new asset character style person place object picture sound @".into(),
            enabled: self.bridge.read(cx).engine().is_some(),
            goal: Goal::Do(Box::new(add)),
        });
        entries.extend(Page::LIST.map(|page| Entry {
            label: format!("Preferences: {}", page.title()),
            detail: vec!["Preferences".into()],
            words: "settings options page".into(),
            enabled: true,
            goal: Goal::Do(Box::new(crate::actions::ShowPreferences { page })),
        }));
        entries.extend(SETTINGS.iter().map(|(page, title, words)| Entry {
            label: (*title).into(),
            detail: vec![format!("Preferences > {}", page.title())],
            words: format!("setting option {words}"),
            enabled: true,
            goal: Goal::Setting(*page, title),
        }));
        entries
    }

    /// The items of a menu. In a submenu of choices ("Wire Style") each is named after it.
    fn add_menu(&self, menu: Menu, under: Option<&str>, to: &mut Vec<Entry>, cx: &App) {
        for item in menu.items {
            match item {
                MenuItem::Action { name, action, .. } => {
                    if action.partial_eq(&NoAction) || action.partial_eq(&FindAction) {
                        continue;
                    }
                    let (enabled, on) = self.menu_state(action.as_ref(), cx);
                    let (label, place) = match under {
                        Some(top) if on.is_some() => (format!("{}: {name}", menu.name), top),
                        _ => (name.to_string(), menu.name.as_ref()),
                    };
                    let mut detail = vec![place.to_owned()];
                    if on == Some(true) {
                        detail.push("On".into());
                    }
                    detail.extend(action_shortcut(action.as_ref()));
                    let words = SHORTCUTS.iter().find(|s| s.runs(action.as_ref()));
                    to.push(Entry {
                        label,
                        detail,
                        words: format!(
                            "{} {}",
                            under.unwrap_or_default(),
                            words.map_or("", |s| s.label)
                        ),
                        enabled,
                        goal: Goal::Do(action),
                    });
                }
                MenuItem::Submenu(sub) => self.add_menu(sub, Some(&menu.name), to, cx),
                _ => {}
            }
        }
    }

    pub(super) fn find_action(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.close_finder(window, cx) || self.covered_by_dialog(window, cx) {
            return;
        }
        let entries = self.entries(cx);
        let items = entries.iter().map(Entry::item).collect();
        let width = theme::px_size(tk::Size::PickListMaxWidth);
        let left = ((window.viewport_size().width - width) / 2.0).max(Pixels::ZERO);
        let top = theme::scaled(tk::dock::FINDER_TOP);
        let under = Bounds::new(point(left, top), size(width, Pixels::ZERO));
        let shell = cx.weak_entity();
        let list = PickList::open(
            "Actions and settings",
            items,
            under,
            window,
            cx,
            move |pick, window, cx| {
                shell
                    .update(cx, |shell, cx| {
                        shell.finder = None;
                        // The list closed into nothing: the shell's keys go on working.
                        if window.focused(cx).is_none() {
                            window.focus(&shell.focus, cx);
                        }
                        cx.notify();
                    })
                    .ok();
                match pick.map(|i| &entries[i].goal) {
                    Some(Goal::Do(action)) => window.dispatch_action(action.boxed_clone(), cx),
                    Some(Goal::Setting(page, title)) => {
                        shell
                            .update(cx, |s, cx| s.show_setting(*page, title, window, cx))
                            .ok();
                    }
                    None => {}
                }
            },
        );
        list.update(cx, |list, cx| {
            list.set_hint("Find an action or a setting", window, cx)
        });
        self.finder = Some(list);
        cx.notify();
    }

    /// Closes the list, if it is open.
    pub(super) fn close_finder(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(list) = self.finder.clone() else {
            return false;
        };
        list.update(cx, |list, cx| list.close(window, cx));
        true
    }

    fn covered_by_dialog(&self, window: &Window, cx: &App) -> bool {
        crate::dialog::is_open(window, cx) || self.setup.read(cx).is_open()
    }
}
