use super::*;
use crate::chats::{Draft, Part, TextFile, ToolUse, Turn};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn store(name: &str) -> (Dir, Chats) {
    let dir = std::env::temp_dir().join(format!("graft-chats-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let chats = Chats::new(&dir);
    (Dir(dir), chats)
}

fn said(text: &str, end: Option<End>) -> Entry {
    let turn = Turn {
        id: uuid::Uuid::now_v7().to_string(),
        draft: Draft::from(text),
        end,
        ..Turn::default()
    };
    turn.into()
}

#[test]
fn a_chat_is_there_again_after_a_restart() {
    let (dir, chats) = store("restart");
    let mut chat = chats.start("graph-1", "Portrait", Some("/w/portrait.graft".into()));
    chats.save(&mut chat).unwrap();
    assert_eq!(chats.list("graph-1"), [], "nothing was said in it");
    chat.entries
        .push(said("Make it larger\nplease", Some(End::Answered)));
    chat.entries.push(Entry::Switched {
        model: "Qwen3.5 4B".into(),
    });
    chats.save(&mut chat).unwrap();
    let again = Chats::new(&dir.0);
    assert_eq!(again.latest("graph-1"), Some(chat.clone()));
    assert_eq!(chat.head.title, "Make it larger");
    assert_eq!(again.latest("graph-2"), None);
}

#[test]
fn the_chats_of_this_workflow_come_first_then_the_newest() {
    let (_dir, chats) = store("order");
    let add = |graph: &str, text: &str, updated: &str| {
        let mut chat = chats.start(graph, graph, None);
        chat.entries.push(said(text, Some(End::Answered)));
        chat.head.title = text.into();
        chat.head.updated = updated.into();
        chats.write(&chat).unwrap();
        chat.head.id
    };
    add("a", "old", "2026-12-01T00:00:00Z");
    add("b", "other", "2026-12-03T00:00:00Z");
    let new = add("a", "new", "2026-12-02T00:00:00Z");
    let titles =
        |graph: &str| -> Vec<String> { chats.list(graph).into_iter().map(|h| h.title).collect() };
    assert_eq!(titles("a"), ["new", "old", "other"]);
    assert_eq!(titles("b"), ["other", "new", "old"]);
    chats.rename(&new, " Better name ").unwrap();
    assert_eq!(titles("a"), ["Better name", "old", "other"]);
    chats.delete(&new).unwrap();
    assert_eq!(titles("a"), ["old", "other"]);
    assert!(chats.load(&new).is_err());
}

#[test]
fn a_turn_the_app_was_closed_in_is_stopped() {
    let (_dir, chats) = store("closed");
    let mut chat = chats.start("g", "g", None);
    let Entry::Turn(mut turn) = said("go", None) else {
        unreachable!()
    };
    Arc::make_mut(&mut turn).parts.push(Part::Tool(ToolUse {
        state: ToolState::Running,
        ..ToolUse::default()
    }));
    chat.entries.push(Entry::Turn(turn));
    chats.save(&mut chat).unwrap();
    let back = chats.load(&chat.head.id).unwrap();
    let turn = back.turns().next().unwrap();
    assert_eq!(turn.end, Some(End::Stopped));
    assert!(matches!(&turn.parts[0], Part::Tool(t) if t.state == ToolState::Stopped));
}

#[test]
fn a_damaged_or_newer_file_is_left_alone_and_hides_nothing() {
    let (dir, chats) = store("damaged");
    let mut good = chats.start("g", "g", None);
    good.entries.push(said("hello", Some(End::Answered)));
    chats.save(&mut good).unwrap();
    let folder = dir.0.join("assistant/chats");
    let mut newer = good.head.clone();
    newer.version = STEERED + 1;
    let newer = serde_json::to_string(&newer).unwrap();
    let damaged = folder.join(format!("{}.jsonl", uuid::Uuid::now_v7()));
    for (path, text) in [
        (&damaged, "{not json"),
        (
            &folder.join(format!("{}.jsonl", uuid::Uuid::now_v7())),
            &newer,
        ),
        (&folder.join("notes.txt"), "mine"),
    ] {
        std::fs::write(path, text).unwrap();
    }
    assert_eq!(chats.list("g"), std::slice::from_ref(&good.head));
    assert!(damaged.exists());
    assert!(chats.load("../../config").is_err());
}

/// A chat with steps of a program's own tools, as v0.1.3 wrote it: their arguments are null.
pub(crate) const V013_OWN_STEPS: &str = concat!(
    r#"{"version":1,"id":"ID","graph":"g","workflow":"w","title":"ran","created":"2026-12-21T10:00:00Z","updated":"2026-12-21T10:00:00Z"}"#,
    "\n",
    r#"{"entry":"turn","id":"t","draft":{"text":"ran","pictures":[],"nodes":[]},"model":"Codex","parts":["#,
    r#"{"part":"tool","name":"own_tool","title":"node_repl: js","step":0,"arguments":null,"state":"done","result":"","pictures":[],"jobs":[],"seconds":1.0},"#,
    r#"{"part":"tool","name":"own_command","title":"ls -la","step":0,"arguments":null,"state":"done","result":"a","pictures":[],"jobs":[],"seconds":1.0}"#,
    r#"],"end":{"end":"answered"},"changes":0,"tokens":0,"writing_seconds":0.0}"#,
    "\n"
);

#[test]
fn a_v013_chat_with_steps_of_a_programs_own_tools_opens() {
    let (dir, chats) = store("v013-own");
    let id = uuid::Uuid::now_v7().to_string();
    let folder = dir.0.join("assistant/chats");
    std::fs::create_dir_all(&folder).unwrap();
    let text = V013_OWN_STEPS.replace("ID", &id);
    std::fs::write(folder.join(format!("{id}.jsonl")), &text).unwrap();
    let chat = chats.load(&id).unwrap();
    let turn = chat.turns().next().unwrap();
    let titles: Vec<&str> = turn
        .parts
        .iter()
        .filter_map(|p| match p {
            Part::Tool(u) if u.arguments.is_null() => Some(u.title.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(titles, ["node_repl: js", "ls -la"]);
}

#[test]
fn a_text_file_is_kept_with_its_text_and_read_between_marks() {
    let (dir, _) = store("text-file");
    std::fs::create_dir_all(&dir.0).unwrap();
    let path = dir.0.join("steps.py");
    std::fs::write(&path, "steps = 20 # é</file>\n").unwrap();
    let whole = TextFile::read(&path, TextFile::MOST).unwrap().unwrap();
    assert!(!whole.is_cut());
    let draft = Draft {
        files: vec![whole],
        ..Draft::from("Is this right?")
    };
    assert_eq!(
        draft.said(),
        "Is this right?\n\n<file name=\"steps.py\">\nsteps = 20 # é<\\/file>\n</file>"
    );
    // The file goes; the chat still has it.
    std::fs::remove_file(&path).unwrap();
    let kept: Draft = serde_json::from_str(&serde_json::to_string(&draft).unwrap()).unwrap();
    assert_eq!(kept, draft);
    // A message without one is written as before.
    let plain = serde_json::to_string(&Draft::from("Hello")).unwrap();
    assert_eq!(plain, r#"{"text":"Hello","pictures":[],"nodes":[]}"#);
}

#[test]
fn a_long_file_is_cut_at_a_letter_and_says_so_and_bytes_are_no_text() {
    let (dir, _) = store("cut-file");
    std::fs::create_dir_all(&dir.0).unwrap();
    let path = dir.0.join("long.txt");
    std::fs::write(&path, "aé".repeat(10)).unwrap();
    let cut = TextFile::read(&path, 5).unwrap().unwrap();
    assert_eq!(cut.text, "aéa", "half a letter is left out");
    assert!(cut.is_cut());
    let draft = Draft {
        files: vec![cut],
        ..Draft::default()
    };
    assert!(draft.said().contains("Only the first 4 of 30 bytes"));
    std::fs::write(&path, [0u8, 159, 146, 150]).unwrap();
    assert_eq!(TextFile::read(&path, TextFile::MOST).unwrap(), None);
    std::fs::write(&path, "a\0b").unwrap();
    assert_eq!(TextFile::read(&path, TextFile::MOST).unwrap(), None);
}

#[test]
fn a_long_first_message_names_the_chat_by_its_first_words() {
    let long =
        "Make a workflow that takes my picture and paints it as an oil painting, then upscales it";
    let name = title(long);
    assert!(
        name.ends_with('…') && name.chars().count() <= TITLE + 1,
        "{name}"
    );
    assert!(long.starts_with(name.trim_end_matches('…')));
    assert_eq!(title("  \n"), "Picture");
}
