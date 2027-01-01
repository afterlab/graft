//! The problems of a workflow in few bytes: each in its line while they fit, else in groups with examples.

use super::{fit, quoted};
use graft_core::{
    graph::{Diagnostic, GraphDoc, Grouping, ProblemGroup, Scope, Severity, summarize},
    types::NodeId,
};
use graft_mcp::lines::Place;
use std::{collections::BTreeSet, fmt::Write};

/// Bytes of the words of one example.
const WORDS: usize = 200;
/// Bytes kept for the line about what was left out.
const REST: usize = 150;

/// What stands first.
pub struct First<'a> {
    /// Nodes the user looks at.
    pub near: &'a BTreeSet<Place>,
    /// The ids of the problems the last edit made.
    pub fresh: &'a [String],
}

/// A problem in one line: where, what (word for word), what helps, and how a missing model is downloaded.
pub fn problem(d: &Diagnostic) -> String {
    let mut out = String::new();
    if d.node.is_some() {
        let _ = write!(
            out,
            "{}: ",
            place(&d.scope, d.node.as_ref(), d.port.as_ref())
        );
    }
    out.push_str(&d.message);
    if let Some(hint) = &d.hint {
        let _ = write!(out, " ({hint})");
    }
    out + &download(d)
}

fn download(d: &Diagnostic) -> String {
    d.download.as_ref().map_or(String::new(), |m| {
        format!(" [download_models plugin={} model={}]", m.plugin, m.model)
    })
}

/// `n_load:image in sg_1`.
pub fn place(
    scope: &Scope,
    node: Option<&NodeId>,
    port: Option<&graft_core::types::PortName>,
) -> String {
    let mut out = node.map_or(String::new(), ToString::to_string);
    if let Some(port) = port {
        let _ = write!(out, ":{port}");
    }
    if !scope.is_root() {
        let _ = write!(out, " in {scope}");
    }
    out
}

/// [`problem`] with the word for how bad it is.
pub fn line(d: &Diagnostic) -> String {
    let word = match d.severity {
        Severity::Error => "problem",
        Severity::Warning => "warning",
        Severity::Info => "note",
    };
    format!("{word}: {}", problem(d))
}

/// All of them in about `bytes`: lines, or groups when those do not fit. Each line ends with a new line.
pub fn told(doc: &GraphDoc, all: &[Diagnostic], first: &First, bytes: usize) -> String {
    let lines: String = all.iter().map(|d| line(d) + "\n").collect();
    match lines.len() <= bytes {
        true => lines,
        false => grouped(doc, all, first, bytes),
    }
}

/// Whether [`told`] writes groups.
pub fn needs_groups(all: &[Diagnostic], bytes: usize) -> bool {
    all.iter().map(|d| line(d).len() + 1).sum::<usize>() > bytes
}

fn grouped(doc: &GraphDoc, all: &[Diagnostic], first: &First, bytes: usize) -> String {
    let near: Vec<Place> = first.near.iter().cloned().collect();
    let how = Grouping {
        near: &near,
        fresh: first.fresh,
        bytes: None,
    };
    let groups = summarize(doc, all, how).groups;
    let mut out = String::new();
    for (i, g) in groups.iter().enumerate() {
        let rest = if i + 1 == groups.len() { 0 } else { REST };
        let room = bytes.saturating_sub(out.len() + rest);
        let examples = (1..=g.examples.len()).rev();
        let mut ways = examples.map(|n| group(g, all, n));
        let least = ways.clone().next_back();
        // The first is there in any case.
        let one = ways.find(|w| w.len() <= room);
        let Some(one) = one.or(least.filter(|_| i == 0)) else {
            let left = &groups[i..];
            let count = |g: &ProblemGroup| format!("{} {}", g.count, g.code);
            let some: Vec<String> = left.iter().take(4).map(count).collect();
            let more = if left.len() > 4 { ", ..." } else { "" };
            let _ = writeln!(
                out,
                "{} more groups: {}{more} (validate_graph shows a group)",
                left.len(),
                some.join(", ")
            );
            break;
        };
        out.push_str(&one);
    }
    out
}

/// `310 problems file.missing (310 files) in sg_0, sg_1, sg_2 and 15 more: n_a:file in sg_0: … [p_x]; n_b:file in sg_0 [p_y]`.
fn group(g: &ProblemGroup, all: &[Diagnostic], examples: usize) -> String {
    let word = match (g.severity, g.count) {
        (Severity::Error, 1) => "problem",
        (Severity::Error, _) => "problems",
        (Severity::Warning, 1) => "warning",
        (Severity::Warning, _) => "warnings",
        (Severity::Info, 1) => "note",
        (Severity::Info, _) => "notes",
    };
    let mut out = format!("{} {word} {}", g.count, g.code);
    match &g.cause {
        Some(cause) => {
            let _ = write!(out, " ({})", fit(&quoted(cause), WORDS));
        }
        None if g.causes > 0 => {
            let _ = write!(out, " ({} different files)", g.causes);
        }
        None => {}
    }
    let scopes: Vec<String> = g.scopes.iter().map(ToString::to_string).collect();
    let _ = write!(out, " in {}", scopes.join(", "));
    if g.more_scopes > 0 {
        let _ = write!(out, " and {} more", g.more_scopes);
    }
    for (i, e) in g.examples.iter().take(examples).enumerate() {
        out.push_str(if i == 0 { ": " } else { "; " });
        let at = place(&e.scope, e.node.as_ref(), e.port.as_ref());
        out.push_str(&at);
        if i == 0 {
            out.push_str(if at.is_empty() { "" } else { ": " });
            out.push_str(&fit(&e.message, WORDS));
        }
        let whole = all.iter().find(|d| d.id.as_ref() == Some(&e.id));
        out.push_str(&whole.map_or(String::new(), download));
        let _ = write!(out, " [{}]", e.id);
    }
    out.push('\n');
    out
}
