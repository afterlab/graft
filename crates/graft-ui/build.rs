//! Embeds every starter graph of `assets/templates/` (sorted by file name), so a package adds a template by
//! dropping a `.graft` file there; no source file lists them. Also embeds the node help pages of the built-in
//! Rust packs (`crates/graft-std/docs/nodes/<Id>.md`), which have no plugin folder to read them from.

use std::{env, fs, path::Path};

fn main() {
    let dir = Path::new(&env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"))
        .join("../../assets/templates");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<_> = fs::read_dir(&dir)
        .map(|rd| rd.filter_map(Result::ok).map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|e| e == "graft"));
    files.sort();
    let mut out = String::from(
        "/// (file stem, graph text) of every embedded template.\npub const FILES: &[(&str, &str)] = &[\n",
    );
    for path in files {
        let stem = path
            .file_stem()
            .expect("a file has a stem")
            .to_string_lossy()
            .into_owned();
        let abs = fs::canonicalize(&path).unwrap_or(path);
        println!("cargo:rerun-if-changed={}", abs.display());
        // Debug formatting quotes and escapes the path (Windows backslashes).
        out.push_str(&format!(
            "    ({stem:?}, include_str!({:?})),\n",
            abs.to_string_lossy()
        ));
    }
    out.push_str("];\n");
    let dest = Path::new(&env::var("OUT_DIR").expect("cargo sets it")).join("templates.rs");
    fs::write(dest, out).expect("OUT_DIR is writable");
    node_pages();
}

fn node_pages() {
    let dir = Path::new(&env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"))
        .join("../graft-std/docs/nodes");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<_> = fs::read_dir(&dir)
        .map(|rd| rd.filter_map(Result::ok).map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|e| e == "md"));
    files.sort();
    let mut out = String::from(
        "/// (node id, Markdown page) of every built-in Rust pack node with a page.\nconst NODE_PAGES: &[(&str, &str)] = &[\n",
    );
    for path in files {
        let stem = path
            .file_stem()
            .expect("a file has a stem")
            .to_string_lossy()
            .into_owned();
        let abs = fs::canonicalize(&path).unwrap_or(path);
        println!("cargo:rerun-if-changed={}", abs.display());
        out.push_str(&format!(
            "    ({stem:?}, include_str!({:?})),\n",
            abs.to_string_lossy()
        ));
    }
    out.push_str("];\n");
    let dest = Path::new(&env::var("OUT_DIR").expect("cargo sets it")).join("node_pages.rs");
    fs::write(dest, out).expect("OUT_DIR is writable");
}
