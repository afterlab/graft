//! The installed nodes as a category tree, for the context menu's "Add Node" cascade and the
//! palette's browse view. A node's category is a path ("sampling > advanced", "image/upscale";
//! `>` and `/` both separate); every plugin's nodes sit under their categories, sorted by title.

use gpui_kit::SharedString;

use crate::editor::Entry;

/// One category: its sub-categories and the nodes directly in it (catalog entry indices).
#[derive(Clone, Debug, Default)]
pub struct Cat {
    /// The path segment as written in the manifest.
    pub name: SharedString,
    /// What menus and the palette show.
    pub label: SharedString,
    pub children: Vec<usize>,
    pub entries: Vec<usize>,
}

/// Categories by id; id 0 is the root (its `name` is empty).
#[derive(Clone, Debug)]
pub struct CatTree {
    pub cats: Vec<Cat>,
}

/// The segments of a category path; an empty category is "other".
pub fn path_of(category: &str) -> Vec<String> {
    let parts: Vec<String> = category.split(['>', '/']).map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect();
    if parts.is_empty() { vec!["other".to_owned()] } else { parts }
}

impl CatTree {
    /// The tree of the `allowed` catalog entries (already ordered by title).
    pub fn build(entries: &[Entry], allowed: impl IntoIterator<Item = usize>) -> Self {
        let mut tree = Self { cats: vec![Cat::default()] };
        for ix in allowed {
            let mut at = 0;
            let mut prefix = String::new();
            for seg in path_of(&entries[ix].spec.category) {
                if !prefix.is_empty() {
                    prefix.push('/');
                }
                prefix.push_str(&seg);
                let found = tree.cats[at].children.iter().copied().find(|&c| tree.cats[c].name.as_ref() == seg);
                at = match found {
                    Some(c) => c,
                    None => {
                        let label = entries[ix].spec.category_label(&prefix).map(str::to_owned).unwrap_or_else(|| crate::display::category_segment(&seg));
                        tree.cats.push(Cat { label: label.into(), name: seg.into(), ..Cat::default() });
                        let id = tree.cats.len() - 1;
                        tree.cats[at].children.push(id);
                        id
                    }
                };
            }
            tree.cats[at].entries.push(ix);
        }
        for i in 0..tree.cats.len() {
            let mut kids = std::mem::take(&mut tree.cats[i].children);
            kids.sort_by(|a, b| tree.cats[*a].label.to_lowercase().cmp(&tree.cats[*b].label.to_lowercase()));
            tree.cats[i].children = kids;
        }
        tree
    }

    /// How many nodes sit in category `id` and below.
    pub fn count(&self, id: usize) -> usize {
        let c = &self.cats[id];
        c.entries.len() + c.children.iter().map(|&k| self.count(k)).sum::<usize>()
    }
}
