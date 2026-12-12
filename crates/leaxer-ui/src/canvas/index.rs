//! A uniform-grid spatial index: culling asks it which nodes and wires touch the visible rectangle,
//! so a frame's cost follows what is on screen, not the size of the graph.

use gpui_kit::*;
use std::cell::RefCell;
use std::collections::HashMap;

/// Cell edge in graph units: a little over one node column, so a node touches few cells.
const CELL: f32 = 512.0;

#[derive(Default)]
pub struct GridIndex {
    cells: HashMap<(i32, i32), Vec<u32>>,
    /// Per item, the query number that last returned it (dedup without a set).
    seen: RefCell<(u32, Vec<u32>)>,
}

fn cell_range(r: Bounds<f32>) -> (i32, i32, i32, i32) {
    let c = |v: f32| (v / CELL).floor() as i32;
    (c(r.origin.x), c(r.origin.y), c(r.origin.x + r.size.width), c(r.origin.y + r.size.height))
}

impl GridIndex {
    pub fn build(items: impl IntoIterator<Item = Bounds<f32>>) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut count = 0;
        for (i, b) in items.into_iter().enumerate() {
            let (x0, y0, x1, y1) = cell_range(b);
            for x in x0..=x1 {
                for y in y0..=y1 {
                    cells.entry((x, y)).or_default().push(i as u32);
                }
            }
            count = i + 1;
        }
        Self { cells, seen: RefCell::new((0, vec![0; count])) }
    }

    /// Items whose cells touch `r`, each once, in ascending order (stable paint order).
    pub fn query(&self, r: Bounds<f32>) -> Vec<u32> {
        let mut seen = self.seen.borrow_mut();
        let (stamp, marks) = &mut *seen;
        *stamp = stamp.wrapping_add(1).max(1);
        let mut out = Vec::new();
        let (x0, y0, x1, y1) = cell_range(r);
        for x in x0..=x1 {
            for y in y0..=y1 {
                for &i in self.cells.get(&(x, y)).into_iter().flatten() {
                    if marks[i as usize] != *stamp {
                        marks[i as usize] = *stamp;
                        out.push(i);
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }
}
