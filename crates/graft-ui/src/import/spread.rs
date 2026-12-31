//! Room between the cards of an imported workflow. Another tool's nodes are shorter than Graft's, so at the places they
//! had there a card would lie on the one under it. Top to bottom, what would lie on something above it moves down under
//! it; columns, order and what is already clear stay as they were, and a frame grows with the nodes it holds.

use graft_graph::{GraphDoc, Scope};
use graft_tokens::{self as tk, Size};
use graft_types::NodeId;
use std::sync::Arc;

use crate::canvas::{geometry, project};
use crate::editor::{Catalog, Editor};

type Rect = [f32; 4];

fn cross(a: Rect, b: Rect) -> bool {
    a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]
}

/// How far each rectangle moves down.
fn pushes(rects: &[Rect], gap: f32) -> Vec<f32> {
    let mut order: Vec<usize> = (0..rects.len()).collect();
    order.sort_by(|a, b| rects[*a][1].total_cmp(&rects[*b][1]).then(a.cmp(b)));
    let mut placed: Vec<Rect> = Vec::with_capacity(rects.len());
    let mut down = vec![0.0; rects.len()];
    for i in order {
        let mut rect = rects[i];
        while let Some(on) = placed.iter().find(|p| cross(**p, rect)) {
            rect[1] = (on[1] + on[3] + gap).ceil();
        }
        down[i] = rect[1] - rects[i][1];
        placed.push(rect);
    }
    down
}

pub(crate) fn spread(doc: &mut GraphDoc, catalog: &Arc<Catalog>) {
    let editor = Editor::new(doc.clone(), catalog.clone());
    let graph = project::project(&editor, &Default::default(), &Default::default(), &[]);
    let Some(layout) = doc.layout.0.get_mut(&Scope::Root.to_string()) else {
        return;
    };
    let cards: Vec<(NodeId, Rect)> = graph
        .nodes
        .iter()
        .map(|n| {
            let b = geometry::node_bounds(n);
            let rect = [b.origin.x, b.origin.y, b.size.width, b.size.height];
            (NodeId::new(n.id.as_ref()), rect)
        })
        .collect();
    let notes: Vec<_> = layout.notes.keys().cloned().collect();
    let rects: Vec<Rect> = cards
        .iter()
        .map(|(_, r)| *r)
        .chain(layout.notes.values().map(|n| n.rect))
        .collect();
    let down = pushes(&rects, tk::size(Size::NodeRowGap));
    for frame in layout.frames.values_mut() {
        let [x, y, w, h] = frame.rect;
        let held = |r: &Rect| r[0] >= x && r[0] < x + w && r[1] >= y && r[1] < y + h;
        let bottom = rects
            .iter()
            .zip(&down)
            .filter(|(r, _)| held(r))
            .map(|(r, d)| r[1] + d + r[3] + tk::size(Size::NodeRowGap))
            .fold(y + h, f32::max);
        frame.rect[3] = (bottom - y).ceil();
    }
    for ((id, rect), down) in cards.iter().zip(&down) {
        if let Some(l) = layout.nodes.get_mut(id) {
            l.pos = [rect[0], rect[1] + down];
        }
    }
    for (id, down) in notes.iter().zip(&down[cards.len()..]) {
        if let Some(n) = layout.notes.get_mut(id) {
            n.rect[1] += down;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{cross, project, pushes, spread};
    use crate::canvas::geometry::node_bounds;
    use crate::editor::{Catalog, Editor};
    use std::path::Path;
    use std::sync::Arc;

    #[test]
    fn what_lies_on_another_moves_under_it_and_the_rest_stays() {
        let rects = [
            [0.0, 0.0, 100.0, 80.0],
            [50.0, 40.0, 100.0, 50.0],
            [60.0, 95.0, 20.0, 10.0],
            [400.0, 0.0, 50.0, 50.0],
        ];
        assert_eq!(pushes(&rects, 10.0), [0.0, 50.0, 55.0, 0.0]);
    }

    /// A ComfyUI workflow opens with no card or note on another one.
    #[test]
    fn imported_workflows_open_without_overlaps() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let packs = vec![
            root.join("python/plugins/graft-core-nodes"),
            root.join("python/plugins/graft-control"),
        ];
        let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
        assert!(problem.is_none(), "{problem:?}");
        let catalog = Arc::new(catalog);
        for sample in [
            "sdxl-ui",
            "sd15-hires-ui",
            "img2img-controlnet-ui",
            "flux-api",
        ] {
            let file = format!("src/import/comfy_samples/{sample}.json");
            let file = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
            let doc = crate::import::comfy::recognise_file(&file).expect("a ComfyUI workflow");
            let done = crate::import::import_comfy(&doc, sample, &catalog, None).unwrap();
            let mut again = done.doc.clone();
            spread(&mut again, &catalog);
            assert_eq!(
                again.layout, done.doc.layout,
                "{sample}: nothing left to move"
            );
            let editor = Editor::new(done.doc.clone(), catalog.clone());
            let graph = project::project(&editor, &Default::default(), &Default::default(), &[]);
            let rects: Vec<[f32; 4]> = graph
                .nodes
                .iter()
                .map(node_bounds)
                .map(|b| [b.origin.x, b.origin.y, b.size.width, b.size.height])
                .chain(done.doc.layout.0["root"].notes.values().map(|n| n.rect))
                .collect();
            for (i, a) in rects.iter().enumerate() {
                for b in &rects[i + 1..] {
                    assert!(!cross(*a, *b), "{sample}: {a:?} on {b:?}");
                }
            }
        }
    }
}
