//! The node header's split between the title and the category. The title always wins: the category (the last segment
//! of its path, "Conditioning / Text Encode" shows "Text Encode"; the hover card has the whole path) stands beside it
//! only where the whole title and the whole category fit, and not where it says what the title says. Both are measured
//! at the size they are drawn at, for small text runs wider than large. The card, the painted compact header, the rename
//! field and the step count over the category share this one fit.

use std::cell::RefCell;
use std::collections::HashMap;

use gpui_kit::*;
use graft_tokens::{self as tk, Space, TypeRole};

use super::geometry;
use super::model::CanvasNode;

/// Shaped text runs a little wider at some zooms than at 1.0 (hinting): the fit keeps this margin, so
/// a path that fits at one zoom is not cut at another.
const SLACK: f32 = 1.02;
/// Zooms closer than this share a fit.
const ZOOM_STEP: f32 = 0.02;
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

type Key = (SharedString, SharedString, u32, u32, bool, bool);

thread_local! {
    static FITS: RefCell<HashMap<Key, HeaderFit>> = RefCell::new(HashMap::new());
}

fn key(node: &CanvasNode, zoom: f32) -> Key {
    (node.title.clone(), node.category.clone(), node.width.to_bits(), (zoom / ZOOM_STEP).round() as u32, node.marked(), node.summary.is_empty())
}

/// The header's fit for `node` drawn at `zoom`, measured with the window's text system (once per title, category,
/// width, zoom and lock state).
pub fn fit(window: &mut Window, node: &CanvasNode, zoom: f32) -> HeaderFit {
    let k = key(node, zoom);
    if let Some(f) = FITS.with(|m| m.borrow().get(&k).cloned()) {
        return f;
    }
    let f = compute(node, |s, role| measure_at(window, s, role, zoom));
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
pub fn cached(node: &CanvasNode, zoom: f32) -> Option<HeaderFit> {
    FITS.with(|m| m.borrow().get(&key(node, zoom)).cloned())
}

/// Where the title ends as it is drawn at `zoom`, from the card's left edge in graph units.
pub fn title_end(window: &mut Window, node: &CanvasNode, zoom: f32) -> f32 {
    let room = fit(window, node, zoom).title_width;
    geometry::title_left() + measure_at(window, &node.title, tk::canvas::NODE_TITLE_TYPE, zoom).min(room)
}

/// The title's room when nothing was measured yet.
pub fn fallback_title_width(node: &CanvasNode) -> f32 {
    inner(node)
}

/// The header from the title's left edge (after the chevron) to its tail (info icon, lock glyph, padding).
fn inner(node: &CanvasNode) -> f32 {
    (node.width - geometry::title_left() - geometry::header_tail(node)).max(0.0)
}

fn compute(node: &CanvasNode, mut measure: impl FnMut(&str, TypeRole) -> f32) -> HeaderFit {
    let room = inner(node);
    let alone = HeaderFit { category: SharedString::default(), category_width: 0.0, title_width: room };
    let text = node.category.rsplit(SEPARATOR).next().unwrap_or_default();
    if text.is_empty() || text.eq_ignore_ascii_case(&node.title) {
        return alone;
    }
    // The gap between the title and the category.
    let room = (room - tk::space(Space::S)).max(0.0);
    let title = measure(&node.title, tk::canvas::NODE_TITLE_TYPE) * SLACK;
    let width = measure(text, tk::canvas::NODE_CATEGORY_TYPE) * SLACK;
    if title + width > room {
        return alone;
    }
    HeaderFit { category: text.to_owned().into(), category_width: width, title_width: room - width }
}

/// A text's width in graph units: shaped at the role's own size (zoom 1.0).
pub fn measure(window: &mut Window, s: &str, role: TypeRole) -> f32 {
    measure_at(window, s, role, 1.0)
}

/// The width in graph units of a text shaped at the size it has at `zoom`.
fn measure_at(window: &mut Window, s: &str, role: TypeRole, zoom: f32) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    let f = tk::font(role);
    let font = Font { weight: FontWeight(f32::from(f.weight)), ..gpui_kit::font(f.family) };
    let text = super::paint::one_line(&s.to_owned().into());
    let run = TextRun { len: text.len(), font, color: transparent_black(), background_color: None, underline: None, strikethrough: None };
    f32::from(window.text_system().shape_line(text, px(f.size * zoom), &[run], None).width) / zoom
}

#[cfg(test)]
mod tests {
    use super::{HeaderFit, compute};

    /// Ten units a letter, at any size.
    fn fit_of(title: &str, category: &str, width: f32) -> HeaderFit {
        let mut node = crate::canvas::model::CanvasNode::default();
        (node.title, node.category, node.width) = (title.to_owned().into(), category.to_owned().into(), width);
        compute(&node, |s, _| s.len() as f32 * 10.0)
    }

    #[test]
    fn the_title_wins_over_the_category() {
        let both = fit_of("Sampler", "Sampling / Core", 400.0);
        assert_eq!(both.category.as_ref(), "Core");
        assert!(both.title_width >= 70.0);
        let cut = fit_of("Text Encode (SDXL)", "Conditioning / Text", 240.0);
        assert!(cut.category.is_empty(), "the whole title first: {cut:?}");
        assert!(cut.title_width >= 180.0, "{cut:?}");
        assert!(fit_of("Empty Latent", "Latent / Empty latent", 600.0).category.is_empty(), "it would say the same twice");
    }
}
