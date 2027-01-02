//! The pictures of the cards: a cover, the last result of a workflow, or a small drawing of a workflow's nodes. They are
//! read off the UI thread when their card comes into view, made small, and let go when the page closes.

use gpui_kit::*;
use graft_graph::{GraphDoc, Scope};
use graft_tokens as tk;
use image::imageops;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::editor::{MAX_GRAPH_BYTES, read_bounded};
use crate::theme;
use crate::viewer::item;

/// The longest side a picture is kept in: a card on a screen with two pixels a point.
const SIDE: u32 = 720;

pub(super) type Outline = Arc<[Bounds<f32>]>;

pub(super) enum Face {
    Asked,
    Picture(Arc<RenderImage>),
    Drawing(Outline),
    /// It cannot be read: the card shows its icon.
    Nothing,
}

/// The nodes of a workflow as they lie on its canvas, in a box of 0 to 1 (the longer side fills it).
pub(super) fn outline(graph: &GraphDoc) -> Outline {
    let Some(layout) = graph.scope_layout(&Scope::Root) else {
        return Arc::default();
    };
    let mut all: Vec<Bounds<f32>> = Vec::new();
    for (id, at) in &layout.nodes {
        let Some(node) = graph.nodes.get(id) else {
            continue;
        };
        let rows = node.inputs.len() as f32 + 1.0;
        let tall = tk::size(tk::Size::NodeTitleBand) + rows * tk::size(tk::Size::NodeRow);
        let wide = at.width.unwrap_or(tk::size(tk::Size::NodeCardWidth));
        let tall = if at.collapsed { tk::size(tk::Size::NodeTitleBand) } else { at.height.unwrap_or(tall) };
        all.push(Bounds::new(point(at.pos[0], at.pos[1]), size(wide, tall)));
    }
    let Some(first) = all.first().copied() else {
        return Arc::default();
    };
    let whole = all.iter().fold(first, |a, b| a.union(b));
    let long = whole.size.width.max(whole.size.height).max(1.0);
    all.iter()
        .map(|b| {
            let at = b.origin - whole.origin;
            Bounds::new(
                point(at.x / long, at.y / long),
                size(b.size.width / long, b.size.height / long),
            )
        })
        .collect()
}

fn read(path: &Path) -> Face {
    if graft_types::docfile::is_workflow_file(path) {
        let text = read_bounded(path, MAX_GRAPH_BYTES, "a workflow").ok();
        let graph = text.and_then(|t| GraphDoc::load(&t).ok());
        return graph.map_or(Face::Nothing, |g| Face::Drawing(outline(&g)));
    }
    let mime = item::mime_for(path);
    if !mime.starts_with("image/") || mime == "image/svg+xml" {
        return item::read_thumb(path, mime).picture.map_or(Face::Nothing, Face::Picture);
    }
    let Ok(whole) = item::decode_rgba(path) else {
        return Face::Nothing;
    };
    let (w, h) = whole.dimensions();
    let scale = (SIDE as f32 / w.max(h).max(1) as f32).min(1.0);
    let side = |length: u32| ((length as f32 * scale) as u32).max(1);
    let small = imageops::thumbnail(&whole, side(w), side(h));
    let small = match small.pixels().any(|p| p.0[3] < 255) {
        true => crate::media::still::image::over_checkerboard(&small),
        false => small,
    };
    Face::Picture(item::render_image(&small))
}

#[derive(Default)]
pub(super) struct Faces(HashMap<PathBuf, Face>);

impl Faces {
    pub fn get(&self, path: &Path) -> Option<&Face> {
        self.0.get(path)
    }

    /// Reads the picture at `path` once; `put` brings it to the view's faces.
    pub fn want<V: 'static>(
        &mut self,
        path: PathBuf,
        cx: &mut Context<V>,
        put: impl FnOnce(&mut V, PathBuf, Face, &mut Context<V>) + 'static,
    ) {
        if self.0.contains_key(&path) {
            return;
        }
        self.0.insert(path.clone(), Face::Asked);
        cx.spawn(async move |this, cx| {
            let from = path.clone();
            let face = cx.background_executor().spawn(async move { read(&from) }).await;
            this.update(cx, |view, cx| put(view, path, face, cx)).ok();
        })
        .detach();
    }

    pub fn put(&mut self, path: PathBuf, face: Face, cx: &mut App) {
        // The page was closed meanwhile.
        match self.0.get_mut(&path) {
            Some(place) => *place = face,
            None => {
                if let Face::Picture(image) = face {
                    cx.drop_image(image, None);
                }
            }
        }
    }

    /// Lets go of the pictures in `dir`: they may be others now.
    pub fn forget_in(&mut self, dir: &Path, cx: &mut App) {
        let gone: Vec<PathBuf> = self.0.keys().filter(|p| p.parent() == Some(dir)).cloned().collect();
        for path in gone {
            if let Some(Face::Picture(image)) = self.0.remove(&path) {
                cx.drop_image(image, None);
            }
        }
    }

    pub fn clear(&mut self, cx: &mut App) {
        for (_, face) in self.0.drain() {
            if let Face::Picture(image) = face {
                cx.drop_image(image, None);
            }
        }
    }
}

/// Draws the nodes in the middle of the room there is.
pub(super) fn drawing(outline: Outline) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let room = bounds.inset(theme::px_space(tk::Space::L));
            let whole = outline.iter().copied().reduce(|a, b| a.union(&b)).unwrap_or_default();
            let (w, h) = (whole.size.width.max(0.01), whole.size.height.max(0.01));
            let scale = (room.size.width / w).min(room.size.height / h);
            let at = room.center() - point(scale * (w / 2.0), scale * (h / 2.0));
            let ink = theme::color(tk::ColorRole::BorderHover);
            for b in outline.iter() {
                let place = Bounds::new(
                    at + point(scale * b.origin.x, scale * b.origin.y),
                    size(scale * b.size.width, scale * b.size.height),
                );
                window.paint_quad(fill(place, ink).corner_radii(theme::px_radius(tk::Radius::Small)));
            }
        },
    )
    .size_full()
}

#[cfg(test)]
mod tests {
    use super::{Face, SIDE, outline, read};
    use gpui_kit::DevicePixels;
    use graft_graph::GraphDoc;
    use std::path::Path;

    #[test]
    fn a_workflow_is_drawn_as_its_nodes_lie() {
        let all = crate::start::templates::templates();
        let t = all.iter().find(|t| t.name == "sdxl-text-to-image").unwrap();
        let drawn = outline(&t.graph);
        assert_eq!(drawn.len(), t.graph.nodes.len());
        for b in drawn.iter() {
            assert!(b.origin.x >= 0.0 && b.right() <= 1.001 && b.origin.y >= 0.0 && b.bottom() <= 1.001, "{b:?}");
        }
        assert!(drawn.iter().any(|b| b.right() > 0.99 || b.bottom() > 0.99), "it fills the box");
        assert!(outline(&GraphDoc::load(r#"{"format":"graft.graph","version":1,"id":"0190a0a0-0000-7000-8000-000000000001","nodes":{}}"#).unwrap()).is_empty());
    }

    #[test]
    fn a_cover_is_read_small_and_a_broken_file_is_nothing() {
        let cover = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/library/covers/sdxl.webp");
        let Face::Picture(image) = read(&cover) else { panic!("a cover is a picture") };
        assert_eq!(image.size(0).width, DevicePixels(SIDE as i32));
        assert!(matches!(read(Path::new("/nowhere/a.png")), Face::Nothing));
        assert!(matches!(read(Path::new("/nowhere/a.graft")), Face::Nothing));
    }
}
