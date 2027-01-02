//! Pages: screens that are a tab of the window beside the workflow tabs, over the canvas (the Model library, Assets). A page
//! keeps its state while its tab is open, and the next session opens it again where it was.
//!
//! A new page is a variant of [`PageKind`] and a view made in [`Page::new`]; the tab, its keys and menus, the switcher,
//! the focus and its rows on the Start page and in the Window menu come with it. Its cards, pictures and list of places are in [`crate::gallery`].

use gpui_kit::*;

use crate::assets_tab::{self, AssetsView};
use crate::canvas::{CloseTabs, TabActivity, WorkflowInfo};
use crate::icons::Icon;
use crate::models::library::{LibraryView, Place};
use crate::popup::Item;
use crate::shell::Shell;
use crate::tab_store::SavedPage;

/// The numbers of pages in the tab row begin here; workflows count from one.
const FIRST: u64 = 1 << 62;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageKind {
    Models,
    Assets,
}

impl PageKind {
    pub const ALL: [Self; 2] = [Self::Models, Self::Assets];

    pub fn title(self) -> &'static str {
        match self {
            Self::Models => "Model library",
            Self::Assets => "Assets",
        }
    }

    /// Its name in the saved tabs.
    fn id(self) -> &'static str {
        match self {
            Self::Models => "models",
            Self::Assets => "assets",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            Self::Models => Icon::Models,
            Self::Assets => Icon::Assets,
        }
    }

    /// What opens it. The Start page and the Window menu list every page by it.
    pub fn action(self) -> Box<dyn Action> {
        match self {
            Self::Models => Box::new(crate::actions::ShowModelLibrary),
            Self::Assets => Box::new(crate::actions::ShowAssets),
        }
    }

    /// The page an action opens, for the lists of actions to show its icon.
    pub fn opened_by(action: &dyn Action) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|page| page.action().partial_eq(action))
    }

    /// Its number in the tab row.
    pub fn uid(self) -> u64 {
        FIRST + self as u64
    }

    pub fn of(uid: u64) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.uid() == uid)
    }
}

pub struct Page {
    pub kind: PageKind,
    pub view: AnyView,
    pub focus: FocusHandle,
}

impl Page {
    fn new(kind: PageKind, shell: &Shell, window: &mut Window, cx: &mut Context<Shell>) -> Self {
        match kind {
            PageKind::Models => {
                let view = cx.new(|cx| LibraryView::new(shell.bridge.clone(), window, cx));
                // Where it is comes back in the next session.
                cx.observe(&view, |shell, _, cx| shell.tabs_changed(cx))
                    .detach();
                Self {
                    kind,
                    focus: view.read(cx).focus.clone(),
                    view: view.into(),
                }
            }
            PageKind::Assets => {
                let view = cx.new(|cx| AssetsView::new(shell.bridge.clone(), window, cx));
                cx.observe(&view, |shell, _, cx| shell.tabs_changed(cx))
                    .detach();
                Self {
                    kind,
                    focus: view.read(cx).focus.clone(),
                    view: view.into(),
                }
            }
        }
    }
}

/// The open pages and the one on screen.
#[derive(Default)]
pub struct Pages {
    open: Vec<Page>,
    shown: Option<PageKind>,
}

impl Pages {
    pub fn shown(&self) -> Option<&Page> {
        self.get(self.shown?)
    }

    pub fn get(&self, kind: PageKind) -> Option<&Page> {
        self.open.iter().find(|p| p.kind == kind)
    }

    /// The canvas comes back; the page stays open behind it.
    pub fn leave(&mut self) {
        self.shown = None;
    }

    /// What the next session opens again.
    pub fn saved(&self, cx: &App) -> Vec<SavedPage> {
        let place = |p: &Page| match p.kind {
            PageKind::Models => {
                let view = p.view.clone().downcast::<LibraryView>().ok();
                view.map(|v| v.read(cx).place().saved())
            }
            PageKind::Assets => {
                let view = p.view.clone().downcast::<AssetsView>().ok();
                view.map(|v| v.read(cx).kept().saved())
            }
        };
        let page = |p: &Page| SavedPage {
            page: p.kind.id().to_owned(),
            place: place(p).unwrap_or_default(),
            shown: self.shown == Some(p.kind),
        };
        self.open.iter().map(page).collect()
    }

    /// The pages as tabs, after those of the workflows.
    pub fn tabs(&self) -> impl Iterator<Item = WorkflowInfo> {
        self.open.iter().map(|p| WorkflowInfo {
            uid: p.kind.uid(),
            title: p.kind.title().to_owned(),
            folder: None,
            path: None,
            dirty: false,
            active: self.shown == Some(p.kind),
            pinned: false,
            preview: false,
            activity: TabActivity::Idle,
            doc: None,
            template: false,
        })
    }
}

impl Shell {
    /// Opens the page in its tab, or goes to that tab.
    pub(crate) fn show_page(
        &mut self,
        kind: PageKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.pages.get(kind).is_none() {
            let page = Page::new(kind, self, window, cx);
            self.pages.open.push(page);
        }
        self.set_start(false, cx);
        self.pages.shown = Some(kind);
        self.focus_canvas(window, cx);
        self.tabs_changed(cx);
        cx.notify();
    }

    /// Opens the pages of the last session again. Whether one of them is on screen.
    pub(crate) fn open_saved_pages(
        &mut self,
        saved: &[SavedPage],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        for s in saved {
            // One of a newer Graft is left out.
            let Some(kind) = PageKind::ALL.into_iter().find(|k| k.id() == s.page) else {
                continue;
            };
            let before = self.pages.shown;
            match kind {
                PageKind::Models => self.show_library(Place::parse(&s.place), window, cx),
                PageKind::Assets => {
                    self.show_assets(None, window, cx);
                    let page = self.pages.get(kind);
                    let view = page.and_then(|p| p.view.clone().downcast::<AssetsView>().ok());
                    if let (Some(view), Some(kept)) = (view, assets_tab::Kept::parse(&s.place)) {
                        view.update(cx, |view, cx| view.come_back(kept, window, cx));
                    }
                }
            }
            if !s.shown {
                self.pages.shown = before;
                self.focus_canvas(window, cx);
            }
        }
        self.pages.shown.is_some()
    }

    fn close_page(&mut self, kind: PageKind, window: &mut Window, cx: &mut Context<Self>) {
        self.pages.open.retain(|p| p.kind != kind);
        if self.pages.shown == Some(kind) {
            self.pages.shown = None;
            self.focus_canvas(window, cx);
        }
        self.tabs_changed(cx);
        cx.notify();
    }

    /// The tabs in the order of the row: the workflows, then the pages. With a page on screen no workflow is.
    pub(crate) fn all_tabs(&self, cx: &App) -> Vec<WorkflowInfo> {
        let mut tabs = self.panels.graph().read(cx).workflows();
        if self.pages.shown.is_some() {
            tabs.iter_mut().for_each(|t| t.active = false);
        }
        tabs.extend(self.pages.tabs());
        tabs
    }

    /// The same by last use: a page on screen first.
    pub(crate) fn tabs_by_use(&self, cx: &App) -> Vec<WorkflowInfo> {
        let mut tabs = self.panels.graph().read(cx).recently_used();
        for page in self.pages.tabs() {
            match page.active {
                true => tabs.insert(0, page),
                false => tabs.push(page),
            }
        }
        tabs
    }

    /// A close command with pages in the row. What is left of it for the workflows, none when it was about pages only.
    pub(crate) fn close_pages(
        &mut self,
        which: CloseTabs,
        uid: Option<u64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<CloseTabs> {
        let page = match uid {
            Some(uid) => PageKind::of(uid),
            None => self.pages.shown,
        };
        let Some(kind) = page else {
            // The pages stand right of every workflow.
            if matches!(which, CloseTabs::Others | CloseTabs::Right | CloseTabs::All) {
                self.pages = Pages::default();
                self.tabs_changed(cx);
            }
            return Some(which);
        };
        match which {
            CloseTabs::This => self.close_page(kind, window, cx),
            CloseTabs::Right => {}
            // Every workflow stands left of the page.
            CloseTabs::Left | CloseTabs::Others => return Some(CloseTabs::All),
            CloseTabs::All => {
                self.close_page(kind, window, cx);
                return Some(which);
            }
            CloseTabs::Saved => return Some(which),
        }
        None
    }

    /// The tab after or before the one on screen.
    pub(crate) fn step_tab(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        let tabs = self.all_tabs(cx);
        let at = tabs.iter().position(|t| t.active).unwrap_or(0);
        let step = if forward { 1 } else { tabs.len() - 1 };
        if let Some(to) = tabs.get((at + step) % tabs.len().max(1)) {
            self.show_workflow(to.uid, window, cx);
        }
    }

    /// The right-click menu of a page's tab.
    pub(crate) fn page_menu(kind: PageKind, me: &Entity<Shell>) -> Vec<Item> {
        let item = |label: &str, which: CloseTabs| {
            let me = me.clone();
            Item::new(label.to_owned(), move |window, cx| {
                me.update(cx, |shell, cx| {
                    shell.close_workflows(which, Some(kind.uid()), window, cx)
                })
            })
        };
        vec![
            item("Close", CloseTabs::This),
            item("Close Others", CloseTabs::Others),
        ]
    }

    /// The Model library, at one of its places.
    pub(crate) fn show_library(
        &mut self,
        place: Option<Place>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.picker = None;
        self.show_page(PageKind::Models, window, cx);
        let page = self.pages.get(PageKind::Models);
        let view = page.and_then(|p| p.view.clone().downcast::<LibraryView>().ok());
        if let (Some(view), Some(place)) = (view, place) {
            view.update(cx, |view, cx| view.go(place, window, cx));
        }
    }

    /// The assets, at one of their places.
    /// Add asset, over the Assets tab, where the new one is seen after Save.
    pub(crate) fn add_asset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.show_assets(None, window, cx);
        let page = self.pages.get(PageKind::Assets);
        if let Some(view) = page.and_then(|p| p.view.clone().downcast::<AssetsView>().ok()) {
            view.update(cx, |view, cx| view.add_files(Vec::new(), false, window, cx));
        }
    }

    pub(crate) fn show_assets(
        &mut self,
        place: Option<assets_tab::Place>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.picker = None;
        self.show_page(PageKind::Assets, window, cx);
        let page = self.pages.get(PageKind::Assets);
        let view = page.and_then(|p| p.view.clone().downcast::<AssetsView>().ok());
        if let (Some(view), Some(place)) = (view, place) {
            view.update(cx, |view, cx| view.go(place, window, cx));
        }
    }
}

#[cfg(any(test, feature = "dev"))]
impl Shell {
    pub(crate) fn library(&self) -> Option<Entity<LibraryView>> {
        let page = self.pages.get(PageKind::Models)?;
        page.view.clone().downcast().ok()
    }

    pub(crate) fn assets(&self) -> Option<Entity<AssetsView>> {
        let page = self.pages.get(PageKind::Assets)?;
        page.view.clone().downcast().ok()
    }

    #[cfg(feature = "dev")]
    pub(crate) fn preset_assets(
        &mut self,
        what: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_assets(None, window, cx);
        if let Some(view) = self.assets() {
            view.update(cx, |v, cx| v.preset(what, window, cx));
        }
    }

    #[cfg(feature = "dev")]
    pub(crate) fn preset_library(
        &mut self,
        place: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(words) = place.strip_prefix("find:") {
            self.show_library(None, window, cx);
            if let Some(view) = self.library() {
                view.update(cx, |v, cx| v.preset_search(words, window, cx));
            }
            return;
        }
        self.show_library(Place::parse(place), window, cx);
    }
}
