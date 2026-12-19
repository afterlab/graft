//! What a plugin asks of a package (`[project].dependencies`), held against the version that is there. Only the
//! part of PEP 440 and PEP 508 that question needs: choosing versions is uv's work.

use super::{plan::normalize, project::requirement_name, sizes::marker_holds};
use std::cmp::Ordering;
use toml::{Table, Value};

/// One entry of a plugin's dependencies that counts on this system.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Need {
    pub name: String,
    /// `>=2.9,<3`; empty when any version will do.
    pub range: String,
    /// It comes from a place of the plugin's own (git, a URL, a folder), not from a package index.
    pub own_copy: bool,
}

impl Need {
    pub(crate) fn admits(&self, version: &str) -> bool {
        !self.own_copy && admits(&self.range, version)
    }
}

/// The dependencies of a `pyproject.toml` whose markers hold here, for Python `python`.
pub(crate) fn needs(doc: &Table, python: (u32, u32)) -> Vec<Need> {
    let sources = doc
        .get("tool")
        .and_then(|t| t.get("uv"))
        .and_then(|u| u.get("sources"))
        .and_then(Value::as_table);
    let listed = doc
        .get("project")
        .and_then(|p| p.get("dependencies"))
        .and_then(Value::as_array);
    let mut out = Vec::new();
    for text in listed.into_iter().flatten().filter_map(Value::as_str) {
        // A URL may hold a semicolon itself: its marker starts after a space.
        let at_url = text.contains('@');
        let (req, marker) = text
            .split_once(if at_url { " ;" } else { ";" })
            .unwrap_or((text, ""));
        if !marker.trim().is_empty() && !marker_holds(marker, python) {
            continue;
        }
        let name = requirement_name(req.trim());
        let from = sources
            .into_iter()
            .flatten()
            .find(|(package, _)| normalize(package) == name);
        let rest = req
            .find(['[', '(', '<', '>', '=', '!', '~', ' '])
            .map_or("", |i| &req[i..])
            .trim();
        // Extras do not matter to the version.
        let rest = match rest.strip_prefix('[') {
            Some(r) => r.split_once(']').map_or("", |(_, r)| r).trim(),
            None => rest,
        };
        out.push(Need {
            name,
            range: if at_url {
                String::new()
            } else {
                rest.trim_matches(['(', ')']).trim().to_string()
            },
            own_copy: at_url || from.is_some_and(|(_, source)| own_copy(source, python)),
        });
    }
    out
}

/// A `[tool.uv.sources]` entry that names something other than a package index.
fn own_copy(source: &Value, python: (u32, u32)) -> bool {
    match source {
        Value::Array(items) => items.iter().any(|s| own_copy(s, python)),
        Value::Table(t) => {
            let here = t
                .get("marker")
                .and_then(Value::as_str)
                .is_none_or(|m| marker_holds(m, python));
            here && ["git", "url", "path", "workspace"]
                .iter()
                .any(|k| t.contains_key(*k))
        }
        _ => false,
    }
}

/// Whether `version` is inside `range` (`>=2.9,<3`). What cannot be read counts as inside: uv then decides.
pub(crate) fn admits(range: &str, version: &str) -> bool {
    let Some(version) = Version::parse(version) else {
        return true;
    };
    range
        .split(',')
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .all(|c| clause(c, &version).unwrap_or(true))
}

fn clause(text: &str, have: &Version) -> Option<bool> {
    let op = ["===", "==", "~=", "!=", ">=", "<=", ">", "<"]
        .into_iter()
        .find(|op| text.starts_with(op))?;
    let asked = text[op.len()..].trim();
    if let Some(start) = asked.strip_suffix(".*") {
        let same = have.starts_with(&Version::parse(start)?);
        return match op {
            "==" => Some(same),
            "!=" => Some(!same),
            _ => None,
        };
    }
    let asked = Version::parse(asked)?;
    let order = have.cmp(&asked);
    // Only a range that names a local version (`==2.9+cpu`) looks at it.
    let equal = order.is_eq() && (asked.local.is_none() || asked.local == have.local);
    Some(match op {
        "==" | "===" => equal,
        "!=" => !equal,
        ">=" => order.is_ge(),
        "<=" => order.is_le(),
        // `>1.0` leaves out 1.0.post1, `<1.0` leaves out 1.0rc1.
        ">" => {
            order.is_gt()
                && !(asked.post.is_none()
                    && have.post.is_some()
                    && have.starts_with(&asked)
                    && have.same_release(&asked))
        }
        "<" => {
            order.is_lt()
                && !(!asked.before_release() && have.before_release() && have.same_release(&asked))
        }
        _ => {
            let mut start = asked.clone();
            start.release.pop();
            order.is_ge() && have.starts_with(&start)
        }
    })
}

/// A PEP 440 version.
#[derive(Clone, Debug)]
struct Version {
    epoch: u64,
    release: Vec<u64>,
    /// 0 alpha, 1 beta, 2 release candidate.
    pre: Option<(u8, u64)>,
    post: Option<u64>,
    dev: Option<u64>,
    local: Option<String>,
}

impl Version {
    fn parse(text: &str) -> Option<Self> {
        let text = text.trim().to_ascii_lowercase();
        let text = text.strip_prefix('v').unwrap_or(&text);
        let (public, local) = match text.split_once('+') {
            Some((p, l)) => (p, Some(l.to_string())),
            None => (text, None),
        };
        let (epoch, rest) = match public.split_once('!') {
            Some((e, r)) => (e.parse().ok()?, r),
            None => (0, public),
        };
        let digits = |s: &str| s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        let release = rest[..end].trim_end_matches('.');
        let mut v = Self {
            epoch,
            release: release
                .split('.')
                .map(|n| n.parse().ok())
                .collect::<Option<_>>()?,
            pre: None,
            post: None,
            dev: None,
            local,
        };
        let mut tail = &rest[release.len()..];
        let separator = ['.', '-', '_'];
        while !tail.is_empty() {
            let bare_post = tail.starts_with('-');
            tail = tail.trim_start_matches(separator);
            let word_end = tail
                .find(|c: char| !c.is_ascii_alphabetic())
                .unwrap_or(tail.len());
            let word = &tail[..word_end];
            tail = tail[word_end..].trim_start_matches(separator);
            let n_end = digits(tail);
            let n = tail[..n_end].parse().unwrap_or(0);
            match word {
                "a" | "alpha" => v.pre = Some((0, n)),
                "b" | "beta" => v.pre = Some((1, n)),
                "rc" | "c" | "pre" | "preview" => v.pre = Some((2, n)),
                "post" | "rev" | "r" => v.post = Some(n),
                "dev" => v.dev = Some(n),
                "" if bare_post && n_end > 0 => v.post = Some(n),
                _ => return None,
            }
            tail = &tail[n_end..];
        }
        Some(v)
    }

    /// The release numbers without the zeros at the end (1.0 is 1).
    fn numbers(&self) -> &[u64] {
        let end = self
            .release
            .iter()
            .rposition(|n| *n != 0)
            .map_or(0, |i| i + 1);
        &self.release[..end]
    }

    fn same_release(&self, other: &Self) -> bool {
        self.epoch == other.epoch && self.numbers() == other.numbers()
    }

    fn before_release(&self) -> bool {
        self.pre.is_some() || (self.dev.is_some() && self.post.is_none())
    }

    /// `2.9.1` starts with `2.9`; numbers that are not there count as zero.
    fn starts_with(&self, start: &Self) -> bool {
        let number = |i: usize| self.release.get(i).copied().unwrap_or(0);
        self.epoch == start.epoch
            && start
                .release
                .iter()
                .enumerate()
                .all(|(i, n)| number(i) == *n)
    }

    fn cmp(&self, other: &Self) -> Ordering {
        let key = |v: &Self| {
            let pre = match v.pre {
                Some((kind, n)) => (kind + 1, n),
                // 1.0.dev1 comes before 1.0a1, 1.0 after 1.0rc1.
                None if v.before_release() => (0, 0),
                None => (4, 0),
            };
            (pre, v.post, v.dev.is_none(), v.dev)
        };
        self.epoch
            .cmp(&other.epoch)
            .then_with(|| self.numbers().cmp(other.numbers()))
            .then_with(|| key(self).cmp(&key(other)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_read_as_pep_440() {
        for (range, version, inside) in [
            (">=2.9,<3", "2.9.1+cu130", true),
            (">=2.9,<3", "3.0.0", false),
            ("<2.9", "2.9.0", false),
            ("", "0.0.1", true),
            ("==2.9.1", "2.9.1+cu130", true),
            ("==2.9.1+cpu", "2.9.1+cu130", false),
            ("==2.11.*", "2.11.0", true),
            ("==2.11.*", "2.9.1", false),
            ("!=2.9.*", "2.9.1", false),
            ("~=1.4.2", "1.4.9", true),
            ("~=1.4.2", "1.5.0", false),
            ("~=1.4", "1.9", true),
            ("==1.0", "1.0.0", true),
            (">1.0", "1.0.post1", false),
            (">1.0", "1.0.1", true),
            (">1.0", "1.0.0.1", true),
            ("<1.0", "1.0rc1", false),
            (">=1.0", "1.0rc1", false),
            (">=1.0rc1", "1.0", true),
            (">=1.0a1", "1.0.dev3", false),
            (">=2024.11", "2026.1.15", true),
            (">=10", "9.9", false),
            (">=1!0.5", "3.0", false),
            (">=1.0.post1", "1.0", false),
            (">=1.0", "1.0.post1.dev2", true),
            ("latest", "1.0", true),
        ] {
            assert_eq!(admits(range, version), inside, "{version} in {range:?}");
        }
    }

    #[test]
    fn needs_hold_for_this_system_and_know_a_copy_of_the_plugins_own() {
        let doc: Table = toml::from_str(
            r#"
[project]
dependencies = ["Torch_Audio[sox] >= 2.9, <3", "numpy", "only-old>=1; python_version < '3.10'",
    "einops (>=0.8)", "fork>=1", "direct @ https://example.org/direct-1.0.whl ; python_version >= '3'", "indexed==1.2"]
[tool.uv.sources]
Fork = { git = "https://example.org/fork" }
indexed = [{ index = "other" }]
"#,
        )
        .unwrap();
        let got: Vec<(String, String, bool)> = needs(&doc, (3, 13))
            .into_iter()
            .map(|n| (n.name, n.range, n.own_copy))
            .collect();
        let row = |n: &str, r: &str, own| (n.to_string(), r.to_string(), own);
        assert_eq!(
            got,
            [
                row("torch-audio", ">= 2.9, <3", false),
                row("numpy", "", false),
                row("einops", ">=0.8", false),
                row("fork", ">=1", true),
                row("direct", "", true),
                row("indexed", "==1.2", false),
            ]
        );
    }
}
