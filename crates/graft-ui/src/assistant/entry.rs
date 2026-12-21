//! The ways into the chat from elsewhere: a node ("Ask the Assistant about this node"), an error (the failed node's
//! card, the Queue, the status bar), the start screen, the Help menu, and "install what this needs" where a workflow
//! lacks models. Each opens the panel and puts words in the box. Nothing is sent: the user reads them, changes them,
//! and presses Send.

use gpui_kit::*;
use graft_assistant::chats::Draft;

use super::panel::AssistantPanel;

/// The place of a node's title in the words of an ask.
const NODE: &str = "{node}";

/// The longest error message that goes into the box.
const MESSAGE: usize = 240;

/// What is put in the box, and which nodes it speaks of (by id).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ask {
    pub text: String,
    pub nodes: Vec<String>,
}

impl Ask {
    /// The Assistant with the cursor in the box, and no words.
    pub fn blank() -> Self {
        Self::default()
    }

    pub fn about_node(id: &str) -> Self {
        Self {
            text: format!("What does {NODE} do?"),
            nodes: vec![id.to_owned()],
        }
    }

    /// An error of a node. `id` is a node of the workflow on screen, else only its `title` is said.
    pub fn about_error(id: Option<&str>, title: &str, message: &str) -> Self {
        let said = message.lines().map(str::trim).find(|l| !l.is_empty());
        let said = said.map(|m| match m.chars().count() > MESSAGE {
            true => format!(
                "{}…",
                m.chars().take(MESSAGE).collect::<String>().trim_end()
            ),
            false => m.to_owned(),
        });
        let who = if id.is_some() { NODE } else { title };
        let text = match said {
            Some(m) => format!("Why did {who} fail? It said: {m}"),
            None => format!("Why did {who} fail?"),
        };
        Self {
            text,
            nodes: id.map(str::to_owned).into_iter().collect(),
        }
    }

    /// The run failed, and no node is named.
    pub fn last_error() -> Self {
        Self {
            text: "Fix the last error".into(),
            nodes: Vec::new(),
        }
    }

    pub fn install() -> Self {
        Self {
            text: "Install what this workflow needs".into(),
            nodes: Vec::new(),
        }
    }

    /// The words of the box: `title` gives the name a node has on the canvas; a node that is not there any more is
    /// "this node" and no chip.
    pub fn resolve(&self, title: impl Fn(&str) -> Option<String>) -> Draft {
        let mut text = self.text.clone();
        let mut nodes = Vec::new();
        for id in &self.nodes {
            match title(id) {
                Some(name) => {
                    text = text.replacen(NODE, &format!("@{name}"), 1);
                    nodes.push(id.clone());
                }
                None => text = text.replacen(NODE, "this node", 1),
            }
        }
        Draft {
            text,
            pictures: Vec::new(),
            nodes,
        }
    }
}

/// Opens the Assistant with the box filled (from any place that has a window).
pub fn ask(ask: Ask, window: &mut Window, cx: &mut App) {
    let action = crate::actions::AskAssistant {
        text: ask.text,
        nodes: ask.nodes,
    };
    window.dispatch_action(Box::new(action), cx);
}

impl AssistantPanel {
    /// Puts an ask in the box. What the user had written stays, with the ask on a line of its own under it.
    pub fn put(&mut self, ask: &Ask, window: &mut Window, cx: &mut Context<Self>) {
        let names = self.names(cx);
        let new = ask.resolve(|id| names.node(id));
        if !new.text.is_empty() {
            let draft = match self.empty_box(cx) {
                true => new,
                false => {
                    let old = self.draft(cx);
                    let mut nodes = old.nodes;
                    for node in new.nodes {
                        if !nodes.contains(&node) {
                            nodes.push(node);
                        }
                    }
                    Draft {
                        text: format!("{}\n{}", old.text, new.text),
                        pictures: old.pictures,
                        nodes,
                    }
                }
            };
            self.fill(draft, window, cx);
        }
        self.focus_box(window, cx);
    }
}

#[cfg(test)]
mod tests {
    use super::Ask;

    fn names(id: &str) -> Option<String> {
        (id == "n1").then(|| "Sampler".to_owned())
    }

    #[test]
    fn a_node_is_named_with_its_title_on_the_canvas() {
        let draft = Ask::about_node("n1").resolve(names);
        assert_eq!(draft.text, "What does @Sampler do?");
        assert_eq!(draft.nodes, ["n1"]);
        // A node that is gone is no chip.
        let draft = Ask::about_node("gone").resolve(names);
        assert_eq!(draft.text, "What does this node do?");
        assert!(draft.nodes.is_empty());
    }

    #[test]
    fn an_error_brings_the_first_line_of_its_message() {
        let long = "x".repeat(400);
        let ask = Ask::about_error(
            Some("n1"),
            "Sampler",
            &format!("\n  Out of memory\nTraceback {long}"),
        );
        let draft = ask.resolve(names);
        assert_eq!(draft.text, "Why did @Sampler fail? It said: Out of memory");
        let ask = Ask::about_error(None, "VAE Decode", &long);
        assert!(
            ask.text
                .starts_with("Why did VAE Decode fail? It said: xxx")
        );
        assert!(ask.text.ends_with('…'));
        assert!(ask.nodes.is_empty());
        assert_eq!(
            Ask::about_error(None, "VAE Decode", "").text,
            "Why did VAE Decode fail?"
        );
    }
}
