//! A run the assistant started: where it is, then what it made. While it goes: the node, its step, a bar, the time and
//! Stop. Then the pictures (a grey shape in their size until they come) and a tile for a sound, a clip or a 3D model;
//! a click opens it in Outputs.

use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::chats::{ToolState, ToolUse};
use graft_engine::{JobId, JobStatus};
use graft_tokens as tk;
use std::path::PathBuf;

use super::time_left;
use crate::assistant::panel::AssistantPanel;
use crate::assistant::rows::Row;
use crate::assistant::{attach, lines, transcript};
use crate::icons::{Icon, icon};
use crate::runs::JobRun;
use crate::theme::{self, StyledExt as _};
use crate::widgets::progress_bar;

type Cx<'a> = Context<'a, AssistantPanel>;

/// What kind of file a result is, for its tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::assistant) enum Kind {
    Picture,
    Sound,
    Clip,
    Model,
    Other,
}

impl Kind {
    pub fn of(mime: &str, name: &str) -> Self {
        let name = name.to_lowercase();
        match mime.split('/').next().unwrap_or_default() {
            "image" => Kind::Picture,
            "audio" => Kind::Sound,
            "video" => Kind::Clip,
            "model" => Kind::Model,
            _ if [".glb", ".gltf", ".obj", ".ply", ".stl", ".usd", ".usdz"]
                .iter()
                .any(|e| name.ends_with(e)) =>
            {
                Kind::Model
            }
            _ => Kind::Other,
        }
    }

    fn glyph(self) -> Icon {
        match self {
            Kind::Picture => Icon::Image,
            Kind::Sound => Icon::Waveform,
            Kind::Clip => Icon::Play,
            Kind::Model => Icon::Mesh,
            Kind::Other => Icon::Frame,
        }
    }
}

/// The run's line, its progress while it goes, and its results.
pub(in crate::assistant) fn run(
    panel: &mut AssistantPanel,
    row: &Row,
    run: &ToolUse,
    cx: &mut Cx,
) -> AnyElement {
    let side = theme::px_size(tk::Size::ChatPicture);
    // It may go on while the answer does something else.
    let alone = panel.goes_on_alone(run, cx);
    let running = run.state == ToolState::Running || alone;
    let results = match run.state {
        ToolState::Done => panel.outputs.read(cx).results_of(&run.jobs),
        _ => Vec::new(),
    };
    let (pictures, others): (Vec<_>, Vec<_>) = results
        .into_iter()
        .partition(|(_, name, mime)| Kind::of(mime, name) == Kind::Picture);
    let pictures: Vec<PathBuf> = pictures.into_iter().map(|(path, ..)| path).collect();
    // The run saved a picture, and Outputs has not listed it yet: for a moment. What it never lists leaves no empty
    // shape: of the preview of a text its first lines stand here.
    let job = panel
        .job_of(run, cx)
        .filter(|_| run.state == ToolState::Done);
    let nothing = pictures.is_empty() && others.is_empty();
    let coming = nothing
        && (lines::made_pictures(run) || lines::went_on(run) && !alone)
        && (job.as_ref()).is_some_and(|j| {
            let ended = j
                .finished
                .is_some_and(|at| at.elapsed() < tk::chat::RESULTS_WITHIN);
            j.saved > 0 && ended
        });
    if coming {
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(tk::chat::RESULTS_WITHIN)
                .await;
            this.update(cx, |_, cx| cx.notify()).ok();
        })
        .detach();
    }
    let text = job.filter(|_| nothing && !coming).and_then(|j| j.text);
    // While the user is asked whether it may run, nothing runs.
    let running = running && (alone || panel.asking_request().is_none());
    let live = running.then(|| live(panel, run, cx));
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(panel.tool_line(row, run, cx))
        .children(live.flatten())
        .when(running || coming, |card| {
            // Where the first picture will be.
            let empty = Skeleton::new().size(side);
            card.child(empty.rounded(theme::px_radius(tk::Radius::Medium)))
        })
        .children(text.filter(|t| !t.trim().is_empty()).map(text_result))
        .when(!pictures.is_empty(), |card| {
            let pieces = attach::pieces_of(&pictures);
            let of = format!("{}-{}", row.key.turn, row.key.part);
            card.child(panel.shown_pieces(pieces, &of, cx))
        })
        .when(!others.is_empty(), |card| {
            card.child(
                div()
                    .w_full()
                    .flex()
                    .flex_wrap()
                    .gap(theme::px_space(tk::Space::Xs))
                    .children(
                        others
                            .into_iter()
                            .enumerate()
                            .map(|(i, (path, name, mime))| {
                                tile(i, path, name, Kind::of(&mime, ""), cx)
                            }),
                    ),
            )
        })
        .into_any_element()
}

/// What the card says of a run while it goes.
#[derive(Debug, PartialEq)]
pub(in crate::assistant) struct Live {
    /// The node that works, as the canvas names it.
    pub title: String,
    pub step: String,
    pub fraction: Option<f32>,
    /// The time so far, and the time left when the pace is known.
    pub times: Vec<String>,
}

/// The node that works now and how far it is. `titled` gives the title a node path has on the canvas.
pub(in crate::assistant) fn live_of(
    job: &JobRun,
    titled: impl Fn(&JobId, &str) -> Option<String>,
) -> Live {
    let spent = job
        .elapsed_ms()
        .map(|ms| lines::seconds(ms as f64 / 1000.0));
    let (title, step, fraction, left) = match job.running() {
        Some(now) => {
            let title = titled(&now.job, &now.node).unwrap_or(now.node.clone());
            let step = match now.total {
                0 => now.activity.clone(),
                total => format!("step {} of {total}", now.step),
            };
            let fraction = (now.total > 0).then(|| now.step as f32 / now.total as f32);
            (
                title,
                step,
                fraction,
                now.eta_ms.map(|ms| time_left(ms.div_ceil(1000))),
            )
        }
        None if job.status == JobStatus::Queued => {
            ("Waiting its turn".to_owned(), String::new(), None, None)
        }
        None => ("Getting ready".to_owned(), String::new(), None, None),
    };
    Live {
        title,
        step,
        fraction,
        times: [spent, left].into_iter().flatten().collect(),
    }
}

/// The run while it goes: node and step, a bar, the time, Stop.
fn live(panel: &AssistantPanel, run: &ToolUse, cx: &mut Cx) -> Option<Div> {
    let job = panel.job_of(run, cx)?;
    let graph = panel.graph.clone();
    let now = live_of(&job, |id, node| {
        graph
            .read(cx)
            .job_node_title(id, node)
            .map(|t| t.to_string())
    });
    let me = cx.entity();
    let alone = panel.goes_on_alone(run, cx).then(|| run.jobs.clone());
    Some(
        super::frame()
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().truncate().child(now.title))
                    .child(
                        div()
                            .flex_none()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(now.step),
                    )
                    .child(
                        transcript::words("run-stop", "Stop").on_click(move |_, _, cx| {
                            me.update(cx, |this, cx| match (&alone, &this.talk) {
                                (Some(jobs), Some(talk)) => talk.stop_runs(jobs.clone()),
                                _ => this.stop(cx),
                            })
                        }),
                    ),
            )
            .child(match now.fraction {
                Some(f) => progress_bar(f, tk::ColorRole::Accent).into_any_element(),
                None => Skeleton::new()
                    .w_full()
                    .h(theme::px_size(tk::Size::ProgressTrack))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .into_any_element(),
            })
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(now.times.join(" · ")),
            ),
    )
}

/// The start of a text the run made.
fn text_result(text: String) -> Div {
    transcript::card().child(
        div()
            .w_full()
            .max_h(theme::px_size(tk::Size::ChatPicture))
            .overflow_hidden()
            .text_color(theme::color(tk::ColorRole::Muted))
            .child(text),
    )
}

/// A result that is not a picture: its kind and name, and a click that shows it in Outputs.
fn tile(ix: usize, path: PathBuf, name: String, kind: Kind, cx: &mut Cx) -> Stateful<Div> {
    let (me, shown) = (cx.entity(), path.clone());
    let tile = div()
        .id(("result", ix))
        .role(Role::Button)
        .aria_label(format!("Show {name} in Outputs"))
        .tab_index(1)
        .h(theme::px_size(tk::Size::ControlRoomy))
        .max_w_full()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .px(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
        .type_role(tk::TypeRole::Ui)
        .child(icon(kind.glyph(), tk::Size::ChatIcon, tk::ColorRole::Muted))
        .child(div().min_w_0().truncate().child(name))
        .on_click(move |_, window, cx| {
            me.update(cx, |this, cx| this.show_result(shown.clone(), cx));
            window.dispatch_action(Box::new(crate::actions::ShowOutputs), cx);
        });
    crate::assets_tab::from::offer(tile, vec![path])
}

impl AssistantPanel {
    /// The job a run card is about: the first of the tool's runs the board still knows.
    fn job_of(&self, run: &ToolUse, cx: &App) -> Option<JobRun> {
        let board = self.bridge.read(cx).board();
        let mut jobs = board.jobs().filter(|j| run.jobs.contains(&j.id.0));
        jobs.next().cloned()
    }

    /// This run goes on though its tool has answered: the user said something meanwhile.
    pub(in crate::assistant) fn goes_on_alone(&self, run: &ToolUse, cx: &App) -> bool {
        let goes = |j: JobRun| j.finished.is_none();
        run.state == ToolState::Done
            && lines::went_on(run)
            && self.job_of(run, cx).is_some_and(goes)
    }

    /// A run of this chat goes on without its tool: its card follows it.
    pub(in crate::assistant) fn follows_a_run(&self) -> bool {
        let turns = self.shown.iter().flat_map(|s| s.chat.turns().rev().take(2));
        turns
            .flat_map(|t| &t.parts)
            .any(|p| matches!(p, graft_assistant::chats::Part::Tool(t) if lines::went_on(t)))
    }

    /// Selects a result in Outputs.
    pub(in crate::assistant) fn show_result(&mut self, path: PathBuf, cx: &mut Cx) {
        self.outputs.update(cx, |o, cx| o.show_file(path, cx));
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, live_of};
    use crate::runs::RunBoard;
    use graft_engine::{JobId, NodeRunState, RunEvent};

    #[test]
    fn a_run_says_its_node_its_step_and_how_far_it_is() {
        let id = JobId("j1".into());
        let mut board = RunBoard::default();
        board.apply(&RunEvent::JobQueued {
            job: id.clone(),
            batch: None,
        });
        let titled = |_: &JobId, node: &str| (node == "n_base").then(|| "Sampler".to_owned());
        let waiting = live_of(board.job(&id).expect("queued"), titled);
        assert_eq!(
            (waiting.title.as_str(), waiting.fraction),
            ("Waiting its turn", None)
        );
        board.apply(&RunEvent::JobStarted { job: id.clone() });
        board.apply(&RunEvent::NodeState {
            job: id.clone(),
            node: "n_base".into(),
            state: NodeRunState::Running {
                step: 12,
                total: 28,
                activity: "Sampling".into(),
            },
        });
        let now = live_of(board.job(&id).expect("running"), titled);
        assert_eq!(now.title, "Sampler");
        assert_eq!(now.step, "step 12 of 28");
        assert_eq!(now.fraction, Some(12.0 / 28.0));
        // A node that is not named on the canvas goes by its path.
        let other = live_of(board.job(&id).expect("running"), |_, _| None);
        assert_eq!(other.title, "n_base");
    }

    #[test]
    fn a_result_is_a_picture_a_sound_a_clip_or_a_model() {
        assert_eq!(Kind::of("image/png", "a.png"), Kind::Picture);
        assert_eq!(Kind::of("audio/wav", "a.wav"), Kind::Sound);
        assert_eq!(Kind::of("video/mp4", "a.mp4"), Kind::Clip);
        assert_eq!(
            Kind::of("application/octet-stream", "scooter.GLB"),
            Kind::Model
        );
        assert_eq!(Kind::of("text/plain", "a.txt"), Kind::Other);
    }
}
