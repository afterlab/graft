//! `cargo xtask check-tokens`: no raw design values
//! outside `crates/graft-tokens`. Every `.rs` file under `crates/graft-ui` gets all rules; the
//! binary `crates/graft` (window start-up, GUI glue) gets the colour and size rules (its CLI timeouts
//! are not design values). Opacities (`with_alpha(0.4)`, `.opacity(0.4)`) and token multiples
//! (`size(X) * 1.5`) are design values too: they get their own token. Comment lines are skipped; a zero size (`px(0.)`) is allowed. Timings in the
//! UI that are not motion tokens (debounce, frame coalescing) also come from `graft-tokens`.

use regex::Regex;
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Rule {
    name: &'static str,
    re: Regex,
    ui_only: bool,
}

fn rules() -> Vec<Rule> {
    let rule = |name, pattern: &str, ui_only| Rule {
        name,
        re: Regex::new(pattern).expect("valid pattern"),
        ui_only,
    };
    vec![
        rule("hex colour", r"#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?\b", false),
        rule(
            "0x colour",
            r"\b0x[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?\b",
            false,
        ),
        rule(
            "colour constructor",
            r"\b(?:rgb|rgba|hsl|hsla)\s*\(\s*(?:0x|-?[0-9.])",
            false,
        ),
        rule(
            "alpha literal",
            r"\b(?:with_alpha|opacity)\(\s*(?:0\.0*[1-9]|[1-9])",
            true,
        ),
        rule(
            "token multiplier",
            r"(?:Size::\w+\)|\bsize\(\s*\w+\s*\))\s*\*\s*[0-9]",
            true,
        ),
        rule(
            "duration",
            r"\bDuration::(?:from_[a-z0-9_]+|new)\s*\(",
            true,
        ),
    ]
}

/// `px(12.)`, `rems(0.75)`, `Pixels(4.0)`, `point(px(1.), …)` arguments: a numeric literal size.
fn size_rule() -> Regex {
    Regex::new(r"\b(?:px|rems|rem|Pixels|Rems)\s*\(\s*(-?[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE]-?[0-9]+)?)(?:_?f32|_?f64)?\s*[,)]")
        .expect("valid pattern")
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                rust_files(&path, out)?;
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

pub fn check(root: &Path) -> anyhow::Result<()> {
    let (rules, size) = (rules(), size_rule());
    let mut bad = Vec::new();
    for (crate_dir, ui) in [("crates/graft-ui", true), ("crates/graft", false)] {
        let mut files = Vec::new();
        rust_files(&root.join(crate_dir), &mut files)?;
        files.sort();
        for path in files {
            let text = fs::read_to_string(&path)?;
            for (i, line) in text.lines().enumerate() {
                let code = line.trim_start();
                if code.starts_with("//") {
                    continue;
                }
                let mut hits: Vec<&str> = rules
                    .iter()
                    .filter(|r| (ui || !r.ui_only) && r.re.is_match(code))
                    .map(|r| r.name)
                    .collect();
                let nonzero = size
                    .captures_iter(code)
                    .any(|c| c[1].replace('_', "").parse::<f64>() != Ok(0.0));
                if nonzero {
                    hits.push("numeric size");
                }
                if !hits.is_empty() {
                    let rel = path.strip_prefix(root).unwrap_or(&path);
                    bad.push(format!(
                        "{}:{}: [{}] {}",
                        rel.display(),
                        i + 1,
                        hits.join(", "),
                        code.trim_end()
                    ));
                }
            }
        }
    }
    if bad.is_empty() {
        println!("tokens: no raw design literals in crates/graft-ui or crates/graft");
        Ok(())
    } else {
        anyhow::bail!(
            "raw design literals outside graft-tokens ({}):\n{}",
            bad.len(),
            bad.join("\n")
        )
    }
}
