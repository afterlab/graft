//! The panel in the real window, over a real engine: only the model's answers are recorded.

use gpui_kit::component::Root;
use gpui_kit::{
    AppContext as _, ClipboardItem, Entity, Focusable as _, TestAppContext, VisualTestContext, px,
    size,
};
use graft_assistant::chats::{End, Part, ToolState, Turn};
use graft_assistant::fake::{Fails, Fake, Script, Step};
use graft_assistant::{Assistant, State};
use graft_core::{Config, EngineApi as _, LocalEngine};
use graft_tokens as tk;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod assets;
mod cards;
mod chats;
mod long;
mod look;
mod steer;

use super::panel::AssistantPanel;
use super::rows::Kind;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView};
use crate::layout_store::LayoutStore;
use crate::shell::Shell;

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The window with the panel open and the cursor in the box.
struct Window<'a> {
    shell: Entity<Shell>,
    panel: Entity<AssistantPanel>,
    canvas: Entity<CanvasView>,
    fake: Fake,
    cx: &'a mut VisualTestContext,
    dir: Dir,
}

fn script(when: &str, steps: Vec<Step>) -> Script {
    Script {
        when: (!when.is_empty()).then(|| when.to_owned()),
        steps,
    }
}

fn add(id: &str) -> Step {
    Step::call(
        "edit_graph",
        json!({"ops": [{"op": "add_node", "id": id, "type": "String"}]}),
    )
}

fn set(id: &str, text: &str) -> Step {
    Step::call(
        "edit_graph",
        json!({"ops": [{"op": "set_input", "to": format!("{id}:value"), "value": text}]}),
    )
}

fn slow(step: Step) -> Step {
    Step {
        word_ms: 40,
        ..step
    }
}

const LONG: &str = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen \
                    fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two";

impl<'a> Window<'a> {
    fn open(name: &str, scripts: Vec<Script>, cx: &'a mut TestAppContext) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-panel-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("ui")).expect("a temporary folder");
        let dir = Dir(dir);
        // Offline while the window opens: the setup screen's plan asks no package server how large its downloads
        // are. Taken back below, since a test downloads.
        let network = dir.0.join("network.toml");
        std::fs::write(&network, "offline = true\n").expect("settings");
        let config = Config {
            data_dir: dir.0.clone(),
            network_file: Some(network.clone()),
            outputs_dir: dir.0.join("out"),
            // Never the folder of whoever runs the tests.
            workflows_dir: Some(dir.0.join("workflows")),
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, false).expect("an engine");
        cx.executor().allow_parking();
        let fake = Fake::new(scripts);
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            crate::actions::install(cx);
            crate::mounts::install(cx);
            super::share(Assistant::scripted(engine.clone(), fake.clone()), cx);
        });
        let (mut shell, own): (Option<Entity<Shell>>, Arc<LocalEngine>) = (None, engine.clone());
        let (_, cx) = cx.add_window_view(|window, cx| {
            let events = own.subscribe();
            let bridge = cx.new(|cx| EngineBridge::new(Some(own), Some(events), cx));
            let store = LayoutStore::in_data_dir(&dir.0);
            let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
            shell = Some(view.clone());
            Root::new(view, window, cx)
        });
        cx.simulate_resize(size(px(1600.0), px(1000.0)));
        cx.run_until_parked();
        let shell = shell.expect("the window made its shell");
        let (panel, canvas) = shell.read_with(cx, |s, _| {
            (s.panels.assistant().clone(), s.panels.graph().clone())
        });
        let mut window = Self {
            shell,
            panel,
            canvas,
            fake,
            cx,
            dir,
        };
        // The Python parts would ask the package servers how large the downloads are.
        window.panel.clone().update_in(window.cx, |p, _, cx| {
            p.hub.update(cx, |h, _| h.without_python_parts())
        });
        // A machine without Python opens the setup dialog at start, which keeps the keyboard (CI is one).
        let setup = window.shell.read_with(window.cx, |s, _| s.setup.clone());
        setup.update(window.cx, |s, cx| s.close(cx));
        window.cx.run_until_parked();
        window.keys("ctrl-i");
        assert!(window.in_box(), "Ctrl+I puts the cursor into the box");
        std::fs::remove_file(network).expect("online again");
        window
    }

    fn keys(&mut self, keys: &str) {
        self.cx.simulate_keystrokes(keys);
        self.cx.run_until_parked();
    }

    fn write(&mut self, text: &str) {
        self.cx.simulate_input(text);
        self.cx.run_until_parked();
    }

    fn ask(&mut self, text: &str) {
        self.write(text);
        self.keys("enter");
    }

    fn in_box(&mut self) -> bool {
        let panel = self.panel.clone();
        panel.update_in(self.cx, |p, window, cx| p.box_focused(window, cx))
    }

    fn in_the_box(&mut self) -> String {
        self.panel.read_with(self.cx, |p, cx| p.draft(cx).text)
    }

    fn read<R>(&mut self, f: impl FnOnce(&AssistantPanel) -> R) -> R {
        self.panel.read_with(self.cx, |p, _| f(p))
    }

    fn act(
        &mut self,
        f: impl FnOnce(
            &mut AssistantPanel,
            &mut gpui_kit::Window,
            &mut gpui_kit::Context<AssistantPanel>,
        ),
    ) {
        self.panel.clone().update_in(self.cx, f);
        self.cx.run_until_parked();
    }

    /// The question over the window: its title and what it says.
    fn asked(&mut self) -> Option<(String, Vec<String>)> {
        self.cx
            .update(|window, cx| crate::dialog::asked(window, cx))
    }

    #[track_caller]
    fn press(&mut self, button: &'static str) {
        let at = self.cx.debug_bounds(button);
        let at = at.unwrap_or_else(|| panic!("no {button}")).center();
        self.cx.simulate_click(at, Default::default());
        self.cx.run_until_parked();
    }

    /// Lets the turn go on until the panel shows this; fails after 20 s.
    #[track_caller]
    fn until(&mut self, what: &str, shows: impl Fn(&AssistantPanel) -> bool) {
        let began = Instant::now();
        while !self.read(&shows) {
            let state = self.read(|p| p.shown.as_ref().map(|s| s.state.clone()));
            assert!(began.elapsed().as_secs() < 20, "{what}: still {state:?}");
            std::thread::sleep(Duration::from_millis(4));
            self.cx.executor().advance_clock(tk::chat::EVERY);
            self.cx.run_until_parked();
        }
    }

    #[track_caller]
    fn ended(&mut self) {
        self.until("the end", |p| {
            !p.running() && last(p).is_some_and(|t| t.end.is_some())
        });
        // Also what follows the last event.
        self.cx.executor().advance_clock(tk::chat::EVERY);
        self.cx.run_until_parked();
    }

    fn last(&mut self) -> Turn {
        self.read(|p| last(p).cloned()).expect("a turn")
    }

    fn kinds(&mut self) -> Vec<Kind> {
        self.read(|p| p.rows.iter().map(|r| r.key.kind).collect())
    }

    pub(super) fn nodes(&mut self) -> Vec<String> {
        let names = self.canvas.read_with(self.cx, |c, _| c.names());
        names.doc.nodes.keys().map(ToString::to_string).collect()
    }
}

fn last(panel: &AssistantPanel) -> Option<&Turn> {
    panel.shown.as_ref()?.chat.turns().next_back()
}

fn text(turn: &Turn) -> String {
    let parts = turn.parts.iter().filter_map(|p| match p {
        Part::Text { text } => Some(text.as_str()),
        _ => None,
    });
    parts.collect()
}

#[gpui_kit::test]
fn a_message_is_answered_and_the_keyboard_stays_in_the_box(cx: &mut TestAppContext) {
    let steps = vec![slow(add("n_fox")), slow(Step::say("There it is."))];
    let mut w = Window::open("answer", vec![script("", steps)], cx);
    w.ask("Add a text");
    assert_eq!(w.in_the_box(), "", "the box is free for the next one");
    let first = w.kinds();
    assert_eq!(
        first.first(),
        Some(&Kind::User),
        "the message is there at once: {first:?}"
    );
    assert!(first.len() > 1, "and a sign of life: {first:?}");
    w.ended();
    assert_eq!(w.nodes(), ["n_fox"]);
    assert_eq!(text(&w.last()), "There it is.");
    assert_eq!(w.last().end, Some(End::Answered));
    let kinds = w.kinds();
    for kind in [Kind::Tool, Kind::Text, Kind::Changes, Kind::Actions] {
        assert!(kinds.contains(&kind), "{kind:?} in {kinds:?}");
    }
    assert!(!kinds.contains(&Kind::Status));
    let id = w.last().id;
    assert_eq!(w.read(|p| p.changed[&id].clone()), "1 node added");
    assert!(w.in_box());
}

#[gpui_kit::test]
fn ctrl_i_opens_and_closes(cx: &mut TestAppContext) {
    let mut w = Window::open("open", vec![script("", vec![Step::say("Yes.")])], cx);
    let open = |w: &mut Window| {
        let shell = w.shell.clone();
        shell.read_with(w.cx, |s, cx| {
            s.shown_panel(gpui_kit::component::dock::DockPlacement::Right, cx)
        })
    };
    assert_eq!(open(&mut w), Some(crate::panels::PanelKind::Assistant));
    w.write("half a thought");
    w.keys("ctrl-i");
    assert_eq!(open(&mut w), None, "pressed in the box it closes the panel");
    let canvas = w.canvas.read_with(w.cx, |c, cx| c.focus_handle(cx));
    let on_canvas = w
        .shell
        .clone()
        .update_in(w.cx, |_, window, _| canvas.is_focused(window));
    assert!(on_canvas, "and the canvas has the keyboard");
    w.keys("ctrl-i");
    assert!(w.in_box());
    assert_eq!(w.in_the_box(), "half a thought");
}

/// Moved to the bottom panel, Ctrl+I shows it there and closes the bottom panel from its box.
#[gpui_kit::test]
fn ctrl_i_follows_the_assistant_to_its_region(cx: &mut TestAppContext) {
    use crate::arrangement::PanelMove;
    use gpui_kit::component::dock::DockPlacement::{Bottom, Right};
    let mut w = Window::open("follow", vec![script("", vec![Step::say("Yes.")])], cx);
    let shell = w.shell.clone();
    shell.update_in(w.cx, |s, window, cx| {
        s.move_panel(
            crate::panels::PanelKind::Assistant,
            PanelMove::To(Bottom, None),
            window,
            cx,
        )
    });
    w.cx.run_until_parked();
    let shown = |w: &mut Window, region| {
        let shell = w.shell.clone();
        shell.read_with(w.cx, |s, cx| s.shown_panel(region, cx))
    };
    assert_eq!(
        shown(&mut w, Bottom),
        Some(crate::panels::PanelKind::Assistant)
    );
    assert_ne!(
        shown(&mut w, Right),
        Some(crate::panels::PanelKind::Assistant)
    );
    assert!(w.in_box(), "the box kept the keyboard through the move");
    w.keys("ctrl-i");
    assert_eq!(
        shown(&mut w, Bottom),
        None,
        "pressed in the box it closes the bottom panel"
    );
    w.keys("ctrl-i");
    assert_eq!(
        shown(&mut w, Bottom),
        Some(crate::panels::PanelKind::Assistant)
    );
    assert!(w.in_box());
}

#[gpui_kit::test]
fn ctrl_enter_while_it_answers_keeps_the_message_for_after(cx: &mut TestAppContext) {
    let scripts = vec![
        script("second", vec![Step::say("And two.")]),
        script("", vec![slow(Step::say(LONG))]),
    ];
    let mut w = Window::open("next", scripts, cx);
    w.ask("first");
    w.until("text", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    w.write("second");
    w.keys("ctrl-enter");
    assert_eq!(steer::waiting(&mut w), ["second"]);
    // Edit gives it back, and it can be kept again.
    let id = w.read(|p| p.shown.as_ref().map(|s| s.chat.waiting[0].id.clone()));
    let id = id.expect("it waits");
    w.act(|p, window, cx| p.take_back(&id, window, cx));
    assert_eq!(w.in_the_box(), "second");
    w.keys("ctrl-enter");
    w.until("the second answer", |p| {
        last(p).is_some_and(|t| text(t) == "And two.")
    });
    w.ended();
    assert!(steer::waiting(&mut w).is_empty());
}

#[gpui_kit::test]
fn escape_stops_and_continue_goes_on(cx: &mut TestAppContext) {
    // The step that goes on says the whole answer, as a model does; the worker leaves out what was written.
    let scripts = vec![script(
        "",
        vec![
            slow(Step::say(LONG)),
            Step::say(&format!("{LONG} The rest.")),
        ],
    )];
    let mut w = Window::open("stop", scripts, cx);
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| text(t).contains("two")));
    w.keys("escape");
    w.ended();
    let stopped = w.last();
    assert_eq!(stopped.end, Some(End::Stopped));
    assert!(text(&stopped).contains("two"), "what was written stays");
    assert!(w.kinds().contains(&Kind::End));
    assert!(w.in_box());
    w.act(|p, window, cx| p.go_on(window, cx));
    // The answer goes on in the background: until it has, the panel still shows the stopped one, which has ended too.
    w.until("it goes on", |p| {
        last(p).is_some_and(|t| t.end == Some(End::Answered))
    });
    w.ended();
    let on = w.last();
    assert_eq!(on.id, stopped.id, "in the same answer");
    assert!(
        text(&on).len() > text(&stopped).len(),
        "stopped at {:?}, went on to {:?}",
        text(&stopped),
        text(&on)
    );
}

#[gpui_kit::test]
fn an_answer_that_goes_on_after_a_stop_shows_the_rest(cx: &mut TestAppContext) {
    let scripts = vec![script(
        "",
        vec![
            slow(Step::say(LONG)),
            Step::say(&format!("{LONG} The rest.")),
        ],
    )];
    let mut w = Window::open("stop-view", scripts, cx);
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| text(t).contains("two")));
    w.keys("escape");
    w.ended();
    let shown = |w: &mut Window| w.read(|p| p.shown_texts());
    assert!(
        shown(&mut w).iter().any(|(_, linked)| *linked),
        "the stopped answer is drawn as complete, with its links"
    );
    w.act(|p, window, cx| p.go_on(window, cx));
    w.until("it goes on", |p| {
        last(p).is_some_and(|t| t.end == Some(End::Answered))
    });
    w.ended();
    assert!(text(&w.last()).ends_with("The rest."));
    w.until("the rest on screen", |p| {
        p.shown_texts()
            .iter()
            .any(|(given, _)| given.contains("The rest."))
    });
}

#[gpui_kit::test]
fn an_answer_that_goes_on_and_ends_between_two_looks_shows_the_rest(cx: &mut TestAppContext) {
    // A turn that goes on can end before the panel looks again: on a busy machine between Continue and its next look.
    let scripts = vec![script(
        "",
        vec![
            slow(Step::say(LONG)),
            Step::say(&format!("{LONG} The rest.")),
        ],
    )];
    let mut w = Window::open("stop-unseen", scripts, cx);
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| text(t).contains("two")));
    w.keys("escape");
    w.ended();
    assert!(w.read(|p| p.shown_texts().iter().any(|(_, linked)| *linked)));
    let talk = w.read(|p| p.talk.clone()).expect("a talk");
    talk.go_on();
    let began = Instant::now();
    while talk
        .snapshot()
        .chat
        .turns()
        .next_back()
        .and_then(|t| t.end.clone())
        != Some(End::Answered)
    {
        assert!(began.elapsed().as_secs() < 20, "the answer goes on");
        std::thread::sleep(Duration::from_millis(2));
    }
    w.ended();
    w.until("the rest on screen", |p| {
        p.shown_texts()
            .iter()
            .any(|(given, linked)| given.contains("The rest.") && *linked)
    });
}

#[gpui_kit::test]
fn undo_takes_the_whole_turn_back(cx: &mut TestAppContext) {
    let scripts = vec![script(
        "",
        vec![
            add("n_a"),
            add("n_b"),
            set("n_a", "fox"),
            Step::say("Done."),
        ],
    )];
    let mut w = Window::open("undo", scripts, cx);
    w.ask("two texts");
    w.ended();
    let id = w.last().id;
    assert_eq!(w.nodes(), ["n_a", "n_b"]);
    assert!(w.kinds().contains(&Kind::Steps), "four steps are one line");
    let button = |w: &mut Window, label: &str| {
        let talk = w.read(|p| p.talk.clone()).expect("a talk");
        let stayed = match label {
            "Undo" => talk.undo(&id),
            _ => talk.redo(&id),
        };
        assert_eq!(stayed, None);
        w.cx.run_until_parked();
    };
    button(&mut w, "Undo");
    assert!(w.nodes().is_empty());
    button(&mut w, "Redo");
    assert_eq!(w.nodes(), ["n_a", "n_b"]);
    // After an edit of the user it would take back more than its own.
    w.canvas.update(w.cx, |c, cx| c.add_a_text_for_test(cx));
    w.cx.run_until_parked();
    let edits = w.read(|p| p.talk.as_ref().map(|t| t.edits(&id)));
    assert_eq!(edits, Some(graft_graph::TurnEdits::Older));
}

/// Nodes made a subgraph and its copy, a frame round them: one answer, one Undo, pressed on its card.
#[gpui_kit::test]
fn undo_takes_a_group_and_a_copy_of_one_answer_back(cx: &mut TestAppContext) {
    let more = |ops: serde_json::Value| Step::call("edit_more", json!({"ops": ops}));
    let scripts = vec![
        script(
            "group",
            vec![
                more(
                    json!([{"op": "collapse_to_subgraph", "ids": ["n_a", "n_b"], "title": "Words",
                    "subgraph": "sg_words", "call": "n_words"}]),
                ),
                more(json!([{"op": "copy_subgraph", "id": "n_words", "subgraph": "sg_own"}])),
                Step::call(
                    "edit_frames",
                    json!({"frames": [{"do": "add", "title": "Mine", "nodes": ["n_words"]}]}),
                ),
                Step::say("Grouped, with a copy of its own."),
            ],
        ),
        script("", vec![add("n_a"), add("n_b"), Step::say("Two texts.")]),
    ];
    let mut w = Window::open("undo-group", scripts, cx);
    let doc = |w: &mut Window| {
        let (doc, _) = w.canvas.read_with(w.cx, |c, _| c.current_workflow());
        let doc = serde_json::to_value(&doc).expect("a workflow");
        let keys = |v: &serde_json::Value| {
            let keys = v.as_object().map(|o| o.keys().cloned().collect());
            keys.unwrap_or_default()
        };
        let (nodes, subgraphs): (Vec<String>, Vec<String>) =
            (keys(&doc["nodes"]), keys(&doc["subgraphs"]));
        (nodes, subgraphs, doc.to_string().contains("\"Mine\""))
    };
    w.ask("two texts");
    w.ended();
    let before = doc(&mut w);
    assert_eq!(before, (vec!["n_a".into(), "n_b".into()], vec![], false));
    w.ask("group them");
    w.ended();
    let grouped = doc(&mut w);
    assert_eq!(grouped.0, ["n_words"]);
    assert!(grouped.1.contains(&"sg_own".to_owned()), "{grouped:?}");
    assert!(grouped.2, "the frame is there");
    assert!(
        w.cx.debug_bounds("show-turn").is_some(),
        "the group is there"
    );
    let at = w.cx.debug_bounds("undo-turn").expect("Undo").center();
    w.press("undo-turn");
    assert_eq!(doc(&mut w), before);
    w.cx.simulate_click(at, Default::default());
    w.cx.run_until_parked();
    assert_eq!(doc(&mut w), grouped, "Redo stands where Undo was");
}

#[gpui_kit::test]
fn a_changed_message_can_keep_the_changes(cx: &mut TestAppContext) {
    change_a_message(true, cx);
}

#[gpui_kit::test]
fn a_changed_message_can_take_the_changes_back(cx: &mut TestAppContext) {
    change_a_message(false, cx);
}

fn change_a_message(keep: bool, cx: &mut TestAppContext) {
    let scripts = vec![
        script("two", vec![add("n_b"), Step::say("Two.")]),
        script("", vec![add("n_a"), Step::say("One.")]),
    ];
    let mut w = Window::open(if keep { "keep" } else { "take-back" }, scripts, cx);
    w.ask("add one");
    w.ended();
    let id = w.last().id;
    w.act(|p, window, cx| p.edit_message(&id, window, cx));
    assert_eq!(w.in_the_box(), "add one");
    assert!(w.in_box());
    w.write(" or two");
    w.keys("enter");
    assert_eq!(
        w.asked().expect("it asks first").0,
        "Replace the answer to “add one”?"
    );
    assert_eq!(text(&w.last()), "One.");
    w.press("ask-cancel");
    assert_eq!(
        w.in_the_box(),
        "add one or two",
        "nothing that was typed is lost"
    );
    w.act(|p, window, cx| p.focus_box(window, cx));
    w.keys("enter");
    w.press(if keep { "ask-main" } else { "ask-take-back" });
    w.ended();
    assert_eq!(w.last().draft.text, "add one or two");
    assert_eq!(
        w.read(|p| p.shown.as_ref().map(|s| s.chat.turns().count())),
        Some(1)
    );
    assert_eq!(
        w.nodes(),
        if keep {
            vec!["n_a", "n_b"]
        } else {
            vec!["n_b"]
        }
    );
    assert_eq!(w.in_the_box(), "");
}

#[gpui_kit::test]
fn up_brings_the_last_message_back_and_shift_enter_makes_a_line(cx: &mut TestAppContext) {
    let mut w = Window::open("up", vec![script("", vec![Step::say("Yes.")])], cx);
    w.ask("Make it blue");
    w.ended();
    w.keys("up");
    assert_eq!(w.in_the_box(), "Make it blue");
    w.keys("shift-enter");
    w.write("and round");
    assert_eq!(w.in_the_box(), "Make it blue\nand round");
    assert_eq!(
        w.read(|p| p.shown.as_ref().map(|s| s.chat.turns().count())),
        Some(1)
    );
}

#[gpui_kit::test]
fn a_node_is_named_with_at(cx: &mut TestAppContext) {
    let mut w = Window::open("at", vec![script("", vec![Step::say("Yes.")])], cx);
    w.canvas.update(w.cx, |c, cx| c.add_a_text_for_test(cx));
    w.cx.run_until_parked();
    let (id, title) = {
        let names = w.canvas.read_with(w.cx, |c, _| c.names());
        names.all().first().cloned().expect("the node")
    };
    w.write("Change @");
    assert_eq!(
        w.read(|p| p.composer.at.as_ref().map(|at| at.items.len())),
        Some(1)
    );
    w.keys("enter");
    assert!(w.read(|p| p.composer.at.is_none()));
    let draft = w.panel.read_with(w.cx, |p, cx| p.draft(cx));
    assert_eq!(
        (draft.text, draft.nodes),
        (format!("Change @{title}"), vec![id.clone()])
    );
    w.write("please");
    w.keys("enter");
    w.ended();
    assert_eq!(w.last().draft.nodes, [id]);
    // The model is loaded at the first letter, in the background: that can come after the answer, so the step is looked for.
    let asked = w.fake.asked();
    let step = asked.iter().rev().find(|r| r.entry.ends_with(":step"));
    let told = format!("{:?}", step.expect("a step").params);
    assert!(
        told.contains(&w.last().draft.nodes[0]),
        "the model is told which node: {told}"
    );
    // An address is no name of a node, and a name nobody has closes the list.
    w.write("mail me@");
    assert!(w.read(|p| p.composer.at.is_none()));
    w.write(" @qqq");
    assert!(w.read(|p| p.composer.at.is_none()));
}

#[gpui_kit::test]
fn a_failure_offers_to_try_again(cx: &mut TestAppContext) {
    let crash = Step {
        fails: Some(Fails::Crash),
        ..Step::say("I look")
    };
    let mut w = Window::open(
        "crash",
        vec![script("", vec![crash, Step::say("Here.")])],
        cx,
    );
    w.ask("help");
    w.ended();
    let Some(End::Failed(failure)) = w.last().end else {
        panic!("{:?}", w.last().end)
    };
    assert_eq!(failure.message, "The assistant stopped");
    let said = w.read(|p| p.said.clone());
    assert_eq!(
        said,
        ("The assistant stopped".to_owned(), true),
        "a failure is heard at once"
    );
    w.act(|p, window, cx| p.go_on(window, cx));
    w.ended();
    assert_eq!(w.last().end, Some(End::Answered));
}

#[gpui_kit::test]
fn an_answer_that_waited_for_python_goes_on_once_it_is_set_up(cx: &mut TestAppContext) {
    let needs = Step {
        fails: Some(Fails::Dependency),
        ..Step::say("I look")
    };
    let mut w = Window::open(
        "python",
        vec![script("", vec![needs, Step::say("Here.")])],
        cx,
    );
    w.ask("help");
    w.ended();
    let set_up = graft_assistant::chats::Help::SetUp;
    assert!(
        matches!(w.last().end, Some(End::Failed(ref f)) if f.help == set_up),
        "{:?}",
        w.last().end
    );
    // The card's Set up has done its work (the setup itself is the engine's): no Try again is needed.
    let hub = w.read(|p| p.hub.clone());
    hub.update(w.cx, |h, cx| h.python_done(Ok(Ok(Vec::new())), cx));
    w.until("the answer", |p| {
        last(p).is_some_and(|t| t.end == Some(End::Answered))
    });
    assert_eq!(text(&w.last()), "Here.");
}

#[gpui_kit::test]
fn a_screen_reader_hears_each_step_once_and_no_words(cx: &mut TestAppContext) {
    let steps = vec![
        slow(add("n_a")),
        slow(Step::call("no_such_tool", json!({}))),
        slow(Step::say(LONG)),
    ];
    let mut w = Window::open("heard", vec![script("", steps)], cx);
    w.ask("go");
    w.ended();
    // Each announcement as it was made: looking at the live region now and then missed one that the next replaced.
    let all = w.read(|p| p.heard.join(" | "));
    assert!(all.starts_with("The assistant is answering"), "{all}");
    assert_eq!(all.matches("Added").count(), 1, "{all}");
    assert!(all.ends_with("The answer is finished"), "{all}");
    assert!(!all.contains("seven"), "{all}");
}

#[gpui_kit::test]
fn scrolled_up_stays_where_it_is(cx: &mut TestAppContext) {
    let lines: Vec<String> = (0..80)
        .map(|i| format!("{i}. a line of the list"))
        .collect();
    let scripts = vec![
        script("more", vec![slow(Step::say(LONG))]),
        script("", vec![Step::say(&lines.join("\n"))]),
    ];
    let mut w = Window::open("scroll", scripts, cx);
    w.ask("a list");
    w.ended();
    let scroll = w.read(|p| p.scroll.clone());
    assert!(
        !scroll.read_with(w.cx, |s, _| s.is_scrolled_up()),
        "it follows the newest"
    );
    w.ask("more");
    w.until("text", |p| last(p).is_some_and(|t| text(t).contains("two")));
    scroll.update(w.cx, |s, cx| {
        s.scroll_to_item(0, cx);
    });
    w.cx.run_until_parked();
    let top = scroll.read_with(w.cx, |s, _| s.logical_scroll_top().item_ix);
    w.ended();
    assert!(scroll.read_with(w.cx, |s, _| s.is_scrolled_up()));
    assert_eq!(
        scroll.read_with(w.cx, |s, _| s.logical_scroll_top().item_ix),
        top
    );
    w.ask("more");
    assert!(
        !scroll.read_with(w.cx, |s, _| s.is_scrolled_up()),
        "sending goes to the newest"
    );
}

#[gpui_kit::test]
fn each_workflow_has_its_chat_and_its_draft(cx: &mut TestAppContext) {
    let mut w = Window::open("tabs", vec![script("", vec![Step::say("Yes.")])], cx);
    // An empty workflow gives its tab to the next one.
    w.canvas.update(w.cx, |c, cx| c.add_a_text_for_test(cx));
    w.cx.run_until_parked();
    w.ask("about the first");
    w.ended();
    w.write("not sent");
    let first = w.canvas.read_with(w.cx, |c, _| c.workflows()[0].uid);
    w.canvas.update(w.cx, |c, cx| {
        c.open_workflow(graft_graph::GraphDoc::new("second"), None, cx)
    });
    w.cx.run_until_parked();
    assert!(
        w.read(|p| p.rows.is_empty()),
        "another workflow, another chat"
    );
    assert_eq!(w.in_the_box(), "");
    let at = w.canvas.read_with(w.cx, |c, _| {
        c.workflows().iter().position(|t| t.uid == first)
    });
    w.canvas
        .update(w.cx, |c, cx| c.activate_workflow(at.expect("its tab"), cx));
    w.cx.run_until_parked();
    assert_eq!(w.last().draft.text, "about the first");
    assert_eq!(w.in_the_box(), "not sent");
}

#[gpui_kit::test]
fn a_tool_that_fails_is_quiet_while_it_goes_on(cx: &mut TestAppContext) {
    let wrong = Step::call(
        "edit_graph",
        json!({"ops": [{"op": "set_value", "input": "gone:value", "value": 1}]}),
    );
    let mut w = Window::open(
        "tool",
        vec![script("", vec![wrong, Step::say("Sorry.")])],
        cx,
    );
    w.ask("go");
    w.ended();
    let turn = w.last();
    let Some(Part::Tool(tool)) = turn.parts.first() else {
        panic!("{:?}", turn.parts)
    };
    assert_eq!(tool.state, ToolState::Failed);
    assert!(!w.kinds().contains(&Kind::Changes), "nothing changed");
}

#[gpui_kit::test]
fn the_arrow_keys_walk_over_the_messages(cx: &mut TestAppContext) {
    let mut w = Window::open("keys", vec![script("", vec![Step::say("Yes.")])], cx);
    for text in ["one", "two", "three"] {
        w.ask(text);
        w.ended();
    }
    w.act(|p, window, cx| window.focus(&p.messages_focus(), cx));
    let at = |w: &mut Window| w.read(|p| Some(p.turn(p.at.as_ref()?)?.draft.text.clone()));
    w.keys("up");
    assert_eq!(
        at(&mut w).as_deref(),
        Some("two"),
        "it starts at the newest"
    );
    w.keys("up up");
    assert_eq!(at(&mut w).as_deref(), Some("one"));
    w.keys("end");
    assert_eq!(at(&mut w).as_deref(), Some("three"));
    w.keys("down");
    assert!(w.in_box(), "under the last message is the box");
}

#[gpui_kit::test]
fn pictures_are_taken_and_other_files_are_not(cx: &mut TestAppContext) {
    let mut w = Window::open("pictures", vec![script("", vec![Step::say("A cat.")])], cx);
    let file = w.dir.0.join("cat.png");
    let pictures = vec![file.clone(), w.dir.0.join("notes.txt"), file.clone()];
    w.act(|p, _, cx| p.add_pictures(pictures, cx));
    assert_eq!(w.read(|p| p.composer.pictures.clone()), [file]);
    // Text is pasted as text.
    w.cx.write_to_clipboard(ClipboardItem::new_string("a word".into()));
    w.keys("ctrl-v");
    assert_eq!(w.in_the_box(), "a word");
}

#[gpui_kit::test]
fn a_starter_fills_the_box_and_sends_nothing(cx: &mut TestAppContext) {
    let mut w = Window::open("starter", vec![script("", vec![Step::say("Yes.")])], cx);
    let starters = |w: &mut Window| {
        let panel = w.panel.clone();
        panel.read_with(w.cx, |p, cx| {
            p.starters(cx).into_iter().map(|s| s.1).collect::<Vec<_>>()
        })
    };
    let empty = [
        "Make a picture from a text",
        "Upscale a photo",
        "Make a short video from a photo",
    ];
    assert_eq!(starters(&mut w), empty);
    w.canvas.update(w.cx, |c, cx| c.add_a_text_for_test(cx));
    w.cx.run_until_parked();
    assert_eq!(
        starters(&mut w),
        ["Explain this workflow", "Make it faster"]
    );
    w.act(|p, window, cx| p.fill("Make it faster".into(), window, cx));
    assert_eq!(w.in_the_box(), "Make it faster");
    assert!(
        w.read(|p| p.rows.is_empty() && p.shown.as_ref().is_none_or(|s| s.state == State::Idle))
    );
}

#[gpui_kit::test]
fn the_view_follows_an_edit_out_of_sight_and_no_other(cx: &mut TestAppContext) {
    let scripts = vec![
        script("rename", vec![set("n_a", "dog"), Step::say("Done.")]),
        script("once more", vec![set("n_a", "cat"), Step::say("Done.")]),
        script("", vec![add("n_a"), Step::say("Done.")]),
    ];
    let mut w = Window::open("view", scripts, cx);
    let view = |w: &mut Window, to| {
        w.canvas.update(w.cx, |c, cx| {
            cx.notify();
            c.view_for_test(to)
        })
    };
    w.ask("add");
    w.ended();
    let near = view(&mut w, None);
    w.ask("rename");
    w.ended();
    assert_eq!(view(&mut w, None), near, "what is on screen does not move");
    view(&mut w, Some([near[0] + 50_000.0, near[1]]));
    w.ask("once more");
    w.ended();
    let back = view(&mut w, None);
    assert!((back[0] - near[0]).abs() < 2_000.0, "{near:?} {back:?}");
    let said = w.canvas.read_with(w.cx, |c, _| c.notice_for_test());
    assert_eq!(said, None, "the chat says it, not the canvas");
}

#[gpui_kit::test]
fn tab_goes_from_the_box_to_its_buttons_and_to_the_messages(cx: &mut TestAppContext) {
    let mut w = Window::open(
        "tab",
        vec![script("", vec![add("n_a"), Step::say("Yes.")])],
        cx,
    );
    w.ask("one");
    w.ended();
    w.write("two");
    // Add, the model, Send, the line of the tool, Show, Undo, Copy, Try again, the messages.
    let messages = w.read(|p| p.messages_focus());
    for _ in 0..9 {
        w.keys("tab");
    }
    let there = w
        .shell
        .clone()
        .update_in(w.cx, |_, window, _| messages.is_focused(window));
    assert!(there, "{:?}", w.kinds());
    w.keys("escape");
    assert!(w.in_box());
    // A button answers when the key comes up.
    w.keys("tab tab tab enter");
    let keystroke = gpui_kit::Keystroke::parse("enter").expect("a key");
    w.cx.simulate_event(gpui_kit::KeyUpEvent { keystroke });
    assert_eq!(w.in_the_box(), "", "Enter on Send sends");
    w.ended();
    assert_eq!(w.last().draft.text, "two");
}

#[gpui_kit::test]
fn an_answer_without_a_word_says_so(cx: &mut TestAppContext) {
    let thought = Step {
        thinking: "Hm.".into(),
        ..Step::default()
    };
    let mut w = Window::open("silent", vec![script("", vec![thought])], cx);
    w.ask("go");
    w.ended();
    assert_eq!(w.last().end, Some(End::Answered));
    assert_eq!(
        w.kinds(),
        [Kind::User, Kind::Thinking, Kind::End, Kind::Actions]
    );
}

#[gpui_kit::test]
fn reading_is_timed_from_its_start(cx: &mut TestAppContext) {
    let step = Step {
        read: 10,
        ..slow(Step::say("Yes."))
    };
    let mut w = Window::open("reading", vec![script("", vec![step])], cx);
    w.ask("go");
    let part = |p: &AssistantPanel| match p.shown.as_ref().map(|s| s.state.clone()) {
        Some(State::Reading { done, .. }) => done,
        _ => 0,
    };
    w.until("the first part", |p| part(p) >= 1);
    let since = w.read(|p| p.since);
    w.until("more", |p| part(p) >= 4);
    assert_eq!(
        w.read(|p| p.since),
        since,
        "each part does not begin it again"
    );
}
