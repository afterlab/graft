//! The tour: a few short steps, each beside the part of the window it is about: the prompt, Run, the results, the models,
//! the Assistant. Everything it names is on screen, so it needs a workflow: the first one opened from Start brings it once
//! (a marker file in the data folder remembers that), and Help > Take the Tour opens an example when there is none
//! (`Shell::take_tour`).

use gpui_kit::*;
use graft_tokens as tk;
use std::collections::HashMap;
use std::path::PathBuf;

use crate::actions::{self, action_shortcut};
use crate::dialog::{Dialog, Held};
use crate::panels::PanelKind;
use crate::{layout_store, theme};

/// Where the tour stands: the step on screen (`None`: closed) and the marker file.
struct Tour {
    step: Option<usize>,
    /// The step that has the keyboard.
    led: Option<usize>,
    marker: PathBuf,
}

impl Global for Tour {}

/// Where the panel buttons of the status bar were drawn last.
#[derive(Default)]
struct Marks(HashMap<PanelKind, Bounds<Pixels>>);

impl Global for Marks {}

/// What the window knows of the places the tour points at.
#[derive(Default)]
pub(crate) struct Ground {
    /// Something else lies over the window: the tour waits.
    pub covered: bool,
    /// The node with the prompt.
    pub prompt: Option<Bounds<Pixels>>,
    pub run: Option<Bounds<Pixels>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spot {
    Prompt,
    Run,
    Button(PanelKind),
}

struct Step {
    spot: Spot,
    title: &'static str,
    text: String,
}

/// " (Ctrl+3)" with the keys the action has now; nothing when it has none.
fn keys(action: &dyn Action) -> String {
    action_shortcut(action)
        .map(|k| format!(" ({k})"))
        .unwrap_or_default()
}

fn steps(prompt: bool) -> Vec<Step> {
    let step = |spot, title, text| Step { spot, title, text };
    let mut steps = vec![
        match prompt {
            true => step(
                Spot::Prompt,
                "Say what you want",
                "This is a workflow. Each box does one thing and hands the result on along the wires. Write your own words here; everything else is set already.".into(),
            ),
            false => step(
                Spot::Prompt,
                "Every box does one thing",
                format!("This is a workflow. Its boxes are nodes, and the wires hand the results on. Edit > Add Node{} finds more of them.", keys(&actions::OpenPalette)),
            ),
        },
        step(
            Spot::Run,
            "Run it",
            format!("Press Run{}. The nodes show how far it is. If a model or Python is missing, Graft says so and offers to get it.", keys(&actions::RunGraph)),
        ),
        step(
            Spot::Button(PanelKind::Outputs),
            "Find your results",
            format!("Every finished picture, video and sound is in Outputs{}. Drag one back onto the canvas to go on from it.", keys(&actions::ShowOutputs)),
        ),
        step(
            Spot::Button(PanelKind::Models),
            "Get models",
            format!("Models{} shows the ones you have and downloads more.", keys(&actions::ShowModels)),
        ),
    ];
    if PanelKind::Assistant.enabled() {
        steps.push(step(
            Spot::Button(PanelKind::Assistant),
            "Or just ask",
            format!(
                "The Assistant{} builds and changes workflows from your words. It runs on this PC.",
                keys(&actions::ShowAssistant)
            ),
        ));
    }
    steps
}

/// An invisible child that remembers where the button of a panel is. Its parent is `relative`.
pub(crate) fn mark(kind: PanelKind) -> impl IntoElement {
    canvas(
        move |bounds, window, cx| {
            let moved = cx.default_global::<Marks>().0.insert(kind, bounds) != Some(bounds);
            if moved && is_on(cx) {
                window.defer(cx, |window, _| window.refresh());
            }
        },
        |_, _, _, _| {},
    )
    .absolute()
    .inset_0()
}

pub(super) fn install(cx: &mut App) {
    let marker = layout_store::resolve_data_dir(None)
        .join("ui")
        .join("tour-seen");
    cx.set_global(Tour {
        step: None,
        led: None,
        marker,
    });
}

pub(super) fn step(cx: &App) -> Option<usize> {
    cx.try_global::<Tour>()?.step
}

pub(crate) fn is_on(cx: &App) -> bool {
    step(cx).is_some()
}

fn go(step: Option<usize>, cx: &mut App) {
    if !cx.has_global::<Tour>() {
        return;
    }
    let tour = cx.global_mut::<Tour>();
    tour.step = step;
    if step.is_none() {
        tour.led = None;
    }
    cx.refresh_windows();
}

/// From the first step: Help > Take the Tour.
pub(crate) fn begin(cx: &mut App) {
    go(Some(0), cx);
}

/// A workflow was opened from Start: the tour comes once.
pub(crate) fn first_workflow(cx: &mut App) {
    // A window under test starts without it: it would lie over everything the pointer does.
    let skip = cfg!(test) || std::env::var_os("GRAFT_NO_TOUR").is_some();
    let new = cx
        .try_global::<Tour>()
        .is_some_and(|t| t.step.is_none() && !t.marker.exists());
    if new && !skip {
        begin(cx);
    }
}

pub(super) fn end(cx: &mut App) {
    // A test has no data folder of its own here.
    if let Some(tour) = cx
        .try_global::<Tour>()
        .filter(|t| t.step.is_some() && !cfg!(test))
    {
        let marker = tour.marker.clone();
        let made = marker.parent().map_or(Ok(()), std::fs::create_dir_all);
        if let Err(e) = made.and_then(|()| std::fs::write(&marker, b"1")) {
            tracing::warn!("could not record that the tour was seen: {e}");
        }
    }
    go(None, cx);
}

pub(super) fn dialog(at: usize, ground: &Ground, held: &Held, cx: &mut App) -> Dialog {
    let mut steps = steps(ground.prompt.is_some());
    let (count, at) = (steps.len(), at.min(steps.len() - 1));
    let Step { spot, title, text } = steps.swap_remove(at);
    let target = match spot {
        Spot::Prompt => ground.prompt,
        Spot::Run => ground.run,
        Spot::Button(kind) => cx
            .try_global::<Marks>()
            .and_then(|m| m.0.get(&kind).copied()),
    };
    let last = at + 1 == count;
    let led = cx.global_mut::<Tour>().led.replace(at);
    if led.is_some_and(|led| led != at) {
        held.next_step();
    }
    let place = format!("{} of {count}", at + 1);
    let mut dialog = Dialog::new("tour", title, held)
        .beside(target)
        .text(text)
        .aside(
            div()
                .id("tour-place")
                .role(Role::Status)
                .aria_label(format!("Step {place}"))
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(place),
        )
        .on_escape(|_, _, cx| end(cx));
    if !last {
        dialog = dialog.cancel("Skip", |_, _, cx| end(cx));
    }
    if at > 0 {
        dialog = dialog.other("back", "Back", move |_, _, cx| go(Some(at - 1), cx));
    }
    match last {
        true => dialog.main("Done", true, |_, _, cx| end(cx)),
        false => dialog.main("Next", true, move |_, _, cx| go(Some(at + 1), cx)),
    }
}
