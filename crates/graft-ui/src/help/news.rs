//! Help > What's New: what the changelog says of this version in short, and the line that offers it once
//! at the first start after an update.

use gpui_kit::*;

use crate::about::REPOSITORY;
use crate::{bridge::Severity, layout_store, snack};

const CHANGELOG: &str = include_str!("../../../../CHANGELOG.md");
const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The window is up and quiet by then.
const SOON: std::time::Duration = std::time::Duration::from_secs(2);

pub(super) const TITLE: &str = "What's New";

/// The version that ran here last, under the data folder.
const MARKER: [&str; 2] = ["ui", "version"];

pub(super) fn install(cx: &mut App) {
    // A window under test has no data folder of its own here.
    if cfg!(test) || std::env::var_os("GRAFT_NO_TOUR").is_some() {
        return;
    }
    let data = layout_store::resolve_data_dir(None);
    let marker = data.join(MARKER[0]).join(MARKER[1]);
    let last = std::fs::read_to_string(&marker).ok();
    let last = last.as_deref().map(str::trim);
    // Before 0.1.5 no version was kept, but the tabs were.
    let updated = came_from_older(last, data.join("ui/tabs.json").exists());
    if last != Some(VERSION) {
        let made = marker.parent().map_or(Ok(()), std::fs::create_dir_all);
        if let Err(e) = made.and_then(|()| std::fs::write(&marker, VERSION)) {
            tracing::warn!("could not record the version: {e}");
        }
    }
    if updated {
        cx.spawn(async move |cx| {
            cx.background_executor().timer(SOON).await;
            cx.update(|cx| {
                let look = snack::Action::new(TITLE, |_, cx| show(cx));
                snack::show(
                    Severity::Info,
                    format!("Graft is now {VERSION}."),
                    vec![look],
                    cx,
                );
            });
        })
        .detach();
    }
}

fn came_from_older(last: Option<&str>, used_before: bool) -> bool {
    let parts =
        |v: &str| -> Vec<u32> { v.split(['.', '-']).map_while(|n| n.parse().ok()).collect() };
    last.map_or(used_before, |last| parts(last) < parts(VERSION))
}

pub(super) fn show(cx: &mut App) {
    // The line that offers it would lie on the page.
    snack::hide(cx);
    let text =
        news(CHANGELOG, VERSION).unwrap_or_else(|| "Nothing is written about this version.".into());
    let all = format!("{REPOSITORY}/releases/tag/v{VERSION}");
    super::open_page(format!("{TITLE} in Graft {VERSION}"), text, Some(all), cx);
}

/// The section of `version`: its headings, and each entry that has bold words in short, as plain words. The others are
/// small things, for All Changes; a version with none that stands out shows them all.
fn news(changelog: &str, version: &str) -> Option<String> {
    let start = format!("## [{version}]");
    let mut lines = changelog.lines().skip_while(|l| !l.starts_with(&start));
    lines.next()?;
    let mut entries: Vec<String> = Vec::new();
    for line in lines.take_while(|l| !l.starts_with("## [")) {
        match entries.last_mut() {
            _ if line.starts_with("### ") => entries.push(format!("\n{line}")),
            _ if line.starts_with("- ") => entries.push(line.to_owned()),
            // A long entry goes on in the next lines.
            Some(entry) if line.starts_with("  ") => *entry = format!("{entry} {}", line.trim()),
            _ => {}
        }
    }
    if entries.iter().any(|e| e.starts_with("- **")) {
        entries.retain(|e| !e.starts_with("- ") || e.starts_with("- **"));
    }
    // A heading with nothing under it says nothing.
    let heading = |e: Option<&String>| e.is_none_or(|e| e.starts_with('\n'));
    let lines: Vec<String> = (entries.iter().enumerate())
        .filter(|(i, e)| !heading(Some(e)) || !heading(entries.get(i + 1)))
        .map(|(_, e)| in_short(e))
        .collect();
    Some(lines.join("\n").trim().to_owned())
}

/// The headline of an entry when it says enough alone, else its first sentence. Bold words the sentence goes on from
/// ("**Undo** goes back …") are no headline.
fn in_short(entry: &str) -> String {
    let headline = entry
        .strip_prefix("- **")
        .and_then(|e| Some(e.split_once("**")?.0))
        .filter(|h| h.ends_with([':', '.']));
    match headline.filter(|h| h.split(' ').count() > 2) {
        Some(headline) => format!("- {}", plain(headline).trim_end_matches([':', '.'])),
        None => first_sentence(&plain(entry)).to_owned(),
    }
}

/// Without the signs of Markdown; a link is its words.
fn plain(text: &str) -> String {
    let text = text.replace("**", "").replace('`', "");
    let mut out = String::new();
    let mut rest = text.as_str();
    while let Some((before, after)) = rest.split_once('[') {
        out.push_str(before);
        match after
            .split_once("](")
            .and_then(|(words, to)| Some((words, to.split_once(')')?.1)))
        {
            Some((words, on)) if !words.contains('[') => {
                out.push_str(words);
                rest = on;
            }
            _ => {
                out.push('[');
                rest = after;
            }
        }
    }
    out + rest
}

fn first_sentence(text: &str) -> &str {
    let mut open = 0;
    for (at, c) in text.char_indices() {
        match c {
            '(' => open += 1,
            ')' => open -= 1,
            '.' if open <= 0 && text[at + 1..].starts_with(' ') => return &text[..=at],
            _ => {}
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::{CHANGELOG, VERSION, came_from_older, news};

    #[test]
    fn an_entry_is_its_headline_or_first_sentence_in_plain_words() {
        let log = "# Changelog\n\n## [0.2.0] - unreleased\n\n### Added\n\n- **A page.** Long\n  story.\n- **A page for `x`:** long story.\n- **The list of x** shows\n  more. And more.\n- Small.\n\n### Fixed\n\n- One.\n\n## [0.1.0]\n\n### Added\n\n- `x` lists (a. b) what\n  [Docs](docs/a.md#b) say. More.\n";
        let said = news(log, "0.2.0").expect("a section");
        assert_eq!(
            said,
            "### Added\n- A page.\n- A page for x\n- The list of x shows more."
        );
        let old = news(log, "0.1.0").expect("a section");
        assert_eq!(
            old, "### Added\n- x lists (a. b) what Docs say.",
            "nothing stands out: all of it"
        );
        assert_eq!(news(log, "9.9.9"), None);
    }

    #[test]
    fn this_version_has_news() {
        let said = news(CHANGELOG, VERSION).expect("a section of this version");
        assert!(
            said.starts_with("### ")
                && said.contains("\n- ")
                && !said.contains("**")
                && !said.contains("]("),
            "{said}"
        );
    }

    #[test]
    fn an_update_is_told_once_and_a_first_start_is_none() {
        assert!(!came_from_older(None, false), "a new PC");
        assert!(came_from_older(None, true), "0.1.4 kept no version");
        assert!(came_from_older(Some("0.1.4"), true));
        assert!(!came_from_older(Some(VERSION), true));
        assert!(!came_from_older(Some("99.0.0"), true), "went back");
    }
}
