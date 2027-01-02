//! The choice of model in the user's config file, `[assistant]`: `model`, `file` or `agent`, one of them (the crate reads
//! them in that order of strength: agent, file, model). `enabled` and everything else in the file stay as they are.

use graft_assistant::models::Choice;
use toml_edit::{DocumentMut, Item};

use crate::prefs::store;

/// Writes the choice into the user's file (Preferences' own file); kept over restarts.
pub fn keep(choice: &Choice) -> Result<(), String> {
    let file = store::user_file().ok_or("Graft has no place for its settings on this PC.")?;
    store::update(&file, |doc| write(doc, choice))
}

pub fn write(doc: &mut DocumentMut, choice: &Choice) {
    let section = choice.to_section(true);
    text(doc, "model", section.model.as_deref());
    store::set_path(doc, "assistant", "file", section.file.as_deref());
    text(doc, "agent", section.agent.as_deref());
}

fn text(doc: &mut DocumentMut, key: &str, value: Option<&str>) {
    match value {
        Some(v) => store::set(doc, "assistant", key, toml_edit::value(v)),
        None => {
            let emptied = doc
                .get_mut("assistant")
                .and_then(Item::as_table_like_mut)
                .is_some_and(|t| {
                    t.remove(key);
                    t.is_empty()
                });
            if emptied {
                doc.remove("assistant");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_assistant::outside::Agent;
    use graft_core::AssistantSection;

    fn after(start: &str, choice: Choice) -> (String, AssistantSection) {
        let mut doc: DocumentMut = start.parse().unwrap();
        write(&mut doc, &choice);
        let text = doc.to_string();
        let read: toml::Table = text.parse().unwrap();
        let section = read
            .get("assistant")
            .map(|v| v.clone().try_into().unwrap())
            .unwrap_or_default();
        (text, section)
    }

    #[test]
    fn each_kind_of_choice_is_written_and_read_back_as_it_was() {
        for choice in [
            Choice::Listed("gemma-4-12b".into()),
            Choice::File("/models/mine.gguf".into()),
            Choice::Outside(Agent::Codex),
            Choice::Recommended,
        ] {
            let (_, section) = after("", choice.clone());
            assert_eq!(Choice::from(&section), choice);
        }
    }

    #[test]
    fn a_new_choice_replaces_the_old_one_and_leaves_the_rest_of_the_file() {
        let start = "# my settings\n[general]\nlanguage = \"en\"\n\n[assistant]\nmodel = \"qwen3.5-4b\"\nfile = \"/old.gguf\"\nenabled = false\nproblem_bytes = 900\n";
        let (text, section) = after(start, Choice::Listed("qwen3.5-9b".into()));
        assert_eq!(section.model.as_deref(), Some("qwen3.5-9b"));
        assert_eq!(section.file, None, "the file named before no longer wins");
        assert!(!section.enabled, "turned off stays off");
        assert_eq!(section.problem_bytes, 900);
        assert!(text.starts_with("# my settings") && text.contains("language = \"en\""));
        // The recommended one is the absence of a choice; the table stays while it holds `enabled`.
        let (text, section) = after(&text, Choice::Recommended);
        assert_eq!(Choice::from(&section), Choice::Recommended);
        assert!(text.contains("enabled = false"));
        // And an empty table goes.
        let (text, _) = after("[assistant]\nmodel = \"x\"\n", Choice::Recommended);
        assert!(!text.contains("assistant"), "{text}");
    }
}
