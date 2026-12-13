//! Printing diagnostics for `validate` and failed runs.

use graft_graph::{Diagnostic, Diagnostics, Severity};

pub fn line(d: &Diagnostic) -> String {
    let level = match d.severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "info",
    };
    let mut at = String::new();
    if let Some(node) = &d.node {
        at.push_str(&format!(" {}", node.0));
        if let Some(port) = &d.port {
            at.push_str(&format!(".{}", port.0));
        }
    }
    let hint = d
        .hint
        .as_ref()
        .map(|h| format!(" (hint: {h})"))
        .unwrap_or_default();
    format!("{level}[{}]{at}: {}{hint}", d.code, d.message)
}

pub fn print(diagnostics: &Diagnostics, json: bool) {
    if json {
        println!("{}", serde_json::to_string(diagnostics).unwrap_or_default());
        return;
    }
    if diagnostics.0.is_empty() {
        println!("ok: no diagnostics");
    }
    for d in &diagnostics.0 {
        println!("{}", line(d));
    }
}
