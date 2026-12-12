//! JSON files as a fold / unfold tree: the parsed document, the set of open containers and the flat
//! rows the viewer draws.

use std::{collections::HashSet, fs::File, io::Read, path::Path};

use leaxer_tokens as tk;
use serde_json::Value;

/// Bytes read from a file at most; a larger document is refused.
const MAX_READ: u64 = 4 << 20;
/// Rows drawn at most; the rest is counted.
const MAX_ROWS: usize = 2000;
/// Containers at depths below this start open.
const OPEN_DEPTH: u32 = 2;
/// Strings longer than this are cut in the tree.
const MAX_STRING_CHARS: usize = 200;

pub type FoldPath = Vec<u32>;

#[derive(Clone, Debug)]
pub struct Row {
    pub depth: u32,
    pub path: FoldPath,
    pub key: Option<String>,
    pub text: String,
    pub ink: tk::ColorRole,
    /// `Some(open)` for a container.
    pub fold: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct JsonTree {
    root: Value,
    open: HashSet<FoldPath>,
    pub rows: Vec<Row>,
    /// Rows left out of `rows` by the cap.
    pub hidden: usize,
    /// Rows at load (the default folds): the viewer's height follows this, not later folds.
    pub initial_rows: usize,
}

impl JsonTree {
    pub fn new(root: Value) -> Self {
        let mut open = HashSet::new();
        open_by_default(&root, &mut Vec::new(), 0, &mut open);
        let mut tree = Self {
            root,
            open,
            rows: Vec::new(),
            hidden: 0,
            initial_rows: 0,
        };
        tree.flatten();
        tree.initial_rows = tree.rows.len() + tree.hidden;
        tree
    }

    pub fn toggle(&mut self, path: &[u32]) {
        if !self.open.remove(path) {
            self.open.insert(path.to_vec());
        }
        self.flatten();
    }

    /// Open every container (`true`) or close all but the root.
    pub fn set_all(&mut self, open: bool) {
        self.open.clear();
        if open {
            collect_containers(&self.root, &mut Vec::new(), &mut self.open);
        } else {
            self.open.insert(Vec::new());
        }
        self.flatten();
    }

    fn flatten(&mut self) {
        let mut rows = Vec::new();
        let mut hidden = 0;
        walk(
            &self.root,
            &mut Vec::new(),
            0,
            None,
            &self.open,
            &mut rows,
            &mut hidden,
        );
        self.rows = rows;
        self.hidden = hidden;
    }
}

fn open_by_default(v: &Value, path: &mut FoldPath, depth: u32, open: &mut HashSet<FoldPath>) {
    if depth >= OPEN_DEPTH {
        return;
    }
    for (i, child) in children(v).into_iter().enumerate() {
        if is_container(child.1) {
            path.push(i as u32);
            open_by_default(child.1, path, depth + 1, open);
            path.pop();
        }
    }
    if is_container(v) {
        open.insert(path.clone());
    }
}

fn collect_containers(v: &Value, path: &mut FoldPath, open: &mut HashSet<FoldPath>) {
    if !is_container(v) {
        return;
    }
    open.insert(path.clone());
    for (i, child) in children(v).into_iter().enumerate() {
        path.push(i as u32);
        collect_containers(child.1, path, open);
        path.pop();
    }
}

fn is_container(v: &Value) -> bool {
    matches!(v, Value::Array(_) | Value::Object(_))
}

/// Children with their display keys (`[i]` for array items).
fn children(v: &Value) -> Vec<(String, &Value)> {
    match v {
        Value::Array(items) => items
            .iter()
            .enumerate()
            .map(|(i, x)| (format!("[{i}]"), x))
            .collect(),
        Value::Object(map) => map.iter().map(|(k, x)| (k.clone(), x)).collect(),
        _ => Vec::new(),
    }
}

fn leaf(v: &Value) -> (String, tk::ColorRole) {
    match v {
        Value::Null => ("null".into(), tk::ColorRole::Faint),
        Value::Bool(b) => (b.to_string(), tk::ColorRole::Warn),
        Value::Number(n) => (n.to_string(), tk::ColorRole::AccentHover),
        Value::String(s) => {
            let cut: String = s.chars().take(MAX_STRING_CHARS).collect();
            let more = if s.chars().count() > MAX_STRING_CHARS {
                "\u{2026}"
            } else {
                ""
            };
            (
                format!("\"{}{more}\"", cut.replace('\n', "\\n")),
                tk::ColorRole::Foreground,
            )
        }
        Value::Array(a) => (format!("[{}]", a.len()), tk::ColorRole::Muted),
        Value::Object(o) => (format!("{{{}}}", o.len()), tk::ColorRole::Muted),
    }
}

fn walk(
    v: &Value,
    path: &mut FoldPath,
    depth: u32,
    key: Option<String>,
    open: &HashSet<FoldPath>,
    rows: &mut Vec<Row>,
    hidden: &mut usize,
) {
    if rows.len() >= MAX_ROWS {
        *hidden += 1;
        return;
    }
    let (text, ink) = leaf(v);
    let fold = is_container(v).then(|| open.contains(path.as_slice()));
    rows.push(Row {
        depth,
        path: path.clone(),
        key,
        text,
        ink,
        fold,
    });
    if fold == Some(true) {
        for (i, (k, child)) in children(v).into_iter().enumerate() {
            path.push(i as u32);
            walk(child, path, depth + 1, Some(k), open, rows, hidden);
            path.pop();
        }
    }
}

pub fn load(path: &Path) -> Result<JsonTree, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let total = file.metadata().map_err(|e| e.to_string())?.len();
    if total > MAX_READ {
        return Err("this JSON file is larger than the tree view reads (4 MiB)".into());
    }
    let mut buf = Vec::new();
    file.take(MAX_READ)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    serde_json::from_slice(&buf)
        .map(JsonTree::new)
        .map_err(|e| format!("not valid JSON: {e}"))
}
