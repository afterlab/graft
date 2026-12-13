//! The node header's split between the title and the category. The title keeps the room it needs up to
//! `1 - CATEGORY_SHARE` of the header; the category takes everything the title leaves free. A path that
//! still does not fit drops whole leading segments ("Conditioning / Text Encode" shows "Text Encode"),
//! so a word is never cut; only a last segment too long on its own ends in an ellipsis. The card, the
//! painted compact header, the rename field and the step count over the category share this one fit.

use std::cell::RefCell;
use std::collections::HashMap;

use gpui_kit::*;
use graft_tokens::{self as tk, Size, Space, TypeRole};

use super::model::CanvasNode;

/// Shaped text runs a little wider at some zooms than at 1.0 (hinting): the fit keeps this margin, so
/// a path that fits at one zoom is not cut at another.
const SLACK: f32 = 1.06;
/// Fits kept before the cache starts over.
const CACHE_MAX: usize = 4096;
const SEPARATOR: &str = " / ";

/// Where the header's parts go, in graph units.
#[derive(Clone, Debug, PartialEq)]
pub struct HeaderFit {
    /// The part of the category path shown (empty when the node has none).
    pub category: SharedString,
    /// The width the category takes at the header's right end.
    pub category_width: f32,
    /// The room for the title, from the header's left padding.
    pub title_width: f32,
}

type Key = (SharedString, SharedString, u32, bool);

thread_local! {
    static FITS: RefCell<HashMap<Key, HeaderFit>> = RefCell::new(HashMap::new());
}

fn key(node: &CanvasNode) -> Key {
    (node.title.clone(), node.category.clone(), node.width.to_bits(), node.locked)
}

/// The header's fit for `node`, measured with the window's text system (once per title, category,
/// width and lock state).
pub fn fit(window: &mut Window, node: &CanvasNode) -> HeaderFit {
    let k = key(node);
    if let Some(f) = FITS.with(|m| m.borrow().get(&k).cloned()) {
        return f;
    }
    let f = compute(node, |s, role| measure(window, s, role));
    FITS.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= CACHE_MAX {
            m.clear();
        }
        m.insert(k, f.clone());
    });
    f
}

/// The fit the card or the painter last measured for `node` as it is now, if any.
pub fn cached(node: &CanvasNode) -> Option<HeaderFit> {
    FITS.with(|m| m.borrow().get(&key(node)).cloned())
}

/// The title's room when nothing was measured yet: the fixed share the category used to take.
pub fn fallback_title_width(node: &CanvasNode) -> f32 {
    let room = inner(node);
    if node.category.is_empty() { room } else { (room - tk::space(Space::S)) * (1.0 - tk::canvas::CATEGORY_SHARE) }
}

/// The header between its paddings, less the lock icon.
fn inner(node: &CanvasNode) -> f32 {
    let pad = tk::space(Space::S);
    let lock = if node.locked { tk::size(Size::IconSmall) + pad } else { 0.0 };
    (node.width - 2.0 * pad - lock).max(0.0)
}

fn compute(node: &CanvasNode, mut measure: impl FnMut(&str, TypeRole) -> f32) -> HeaderFit {
    let room = inner(node);
    if node.category.is_empty() {
        return HeaderFit { category: SharedString::default(), category_width: 0.0, title_width: room };
    }
    // The gap between the title and the category.
    let room = (room - tk::space(Space::S)).max(0.0);
    let title = measure(&node.title, tk::canvas::NODE_TITLE_TYPE) * SLACK;
    let cat_room = room - title.min(room * (1.0 - tk::canvas::CATEGORY_SHARE));
    let segments: Vec<&str> = node.category.split(SEPARATOR).collect();
    let chosen = (0..segments.len()).find_map(|i| {
        let text = segments[i..].join(SEPARATOR);
        let w = measure(&text, tk::canvas::NODE_CATEGORY_TYPE) * SLACK;
        (w <= cat_room).then_some((text, w))
    });
    let (text, width) = chosen.unwrap_or_else(|| (segments.last().copied().unwrap_or_default().to_owned(), cat_room));
    HeaderFit { category: text.into(), category_width: width, title_width: (room - width).max(0.0) }
}

/// A text's width in graph units: shaped at the role's own size (zoom 1.0).
fn measure(window: &mut Window, s: &str, role: TypeRole) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    let f = tk::font(role);
    let font = Font { weight: FontWeight(f32::from(f.weight)), ..gpui_kit::font(f.family) };
    let text: SharedString = s.to_owned().into();
    let run = TextRun { len: text.len(), font, color: transparent_black(), background_color: None, underline: None, strikethrough: None };
    f32::from(window.text_system().shape_line(text, px(f.size), &[run], None).width)
}
