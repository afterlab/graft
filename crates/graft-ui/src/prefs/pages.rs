//! The Preferences page registry (C0-ui, SM21). A lane module owns a `static ExtraPage` and is listed
//! once in [`EXTRA`]; a page shows in the sidebar when its `enabled` is true.

use gpui_kit::*;

use super::PrefsWindow;

pub type RenderPage = fn(&mut PrefsWindow, &mut Window, &mut Context<PrefsWindow>) -> AnyElement;

pub struct ExtraPage {
    pub title: &'static str,
    pub enabled: bool,
    pub render: RenderPage,
}

#[allow(dead_code)]
fn empty(_: &mut PrefsWindow, _: &mut Window, _: &mut Context<PrefsWindow>) -> AnyElement {
    div().into_any_element()
}

impl ExtraPage {
    /// A registered page that is not shown yet.
    #[allow(dead_code)]
    pub const fn hidden(title: &'static str) -> Self {
        Self { title, enabled: false, render: empty }
    }
}

/// Every page lane modules add, in sidebar order (after the built-in pages).
pub static EXTRA: &[&ExtraPage] = &[
    &crate::privacy::PREFS_PAGE,
    &crate::notify::PREFS_PAGE,
    &crate::awake::PREFS_PAGE,
];

/// The pages to show: index into [`EXTRA`] and the page.
pub(super) fn shown() -> impl Iterator<Item = (u8, &'static ExtraPage)> {
    EXTRA.iter().enumerate().filter(|(_, p)| p.enabled).map(|(i, p)| (i as u8, *p))
}
