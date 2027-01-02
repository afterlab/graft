//! A run the assistant started: where it is, then what it made. While it goes: the node, its step, a bar, the time and
//! Stop. Then the pictures (a grey shape in their size until they come) and a tile for a sound, a clip or a 3D model;
//! a click opens it in Outputs.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::State;
use graft_assistant::chats::{Part, ToolState, ToolUse};
use graft_engine::{JobId, JobStatus};
use graft_tokens as tk;
use std::path::PathBuf;

use super::time_left;
use crate::assistant::panel::AssistantPanel;
use crate::assistant::rows::Row;
use crate::assistant::{attach, lines, transcript};
use crate::icons::{Icon, icon};
use crate::moving::Skeleton;
use crate::runs::{JobRun, Tally};
use crate::theme::{self, StyledExt as _};
use crate::widgets::progress_bar;

type Cx<'a> = Context<'a, AssistantPanel>;

/// Pictures a card shows, and texts: the rest is in Outputs.
const PICTURES: usize = 12;
const TEXTS: usize = 6;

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
    // Of several runs the first ones have made something while the others go.
    let results = match run.state {
        ToolState::Done => panel.outputs.read(cx).results_of(&run.jobs),
        _ if run.jobs.len() > 1 => panel.outputs.read(cx).results_of(&run.jobs),
        _ => Vec::new(),
    };
    let (mut pictures, others): (Vec<_>, Vec<_>) = results
        .into_iter()
        .partition(|(_, _, name, mime)| Kind::of(mime, name) == Kind::Picture);
    let more = pictures.len().saturating_sub(PICTURES);
    pictures.truncate(PICTURES);
    let captions: Vec<String> = (pictures.iter())
        .map(|(at, ..)| panel.given_to(run, *at, cx))
        .map(Option::unwrap_or_default)
        .collect();
    let pictures: Vec<PathBuf> = pictures.into_iter().map(|(_, path, ..)| path).collect();
    // The run saved a picture, and Outputs has not listed it yet: for a moment. What it never lists leaves no empty
    // shape: of the preview of a text its first lines stand here.
    let done = run.state == ToolState::Done;
    let nothing = pictures.is_empty() && others.is_empty();
    let coming = done
        && nothing
        && (lines::made_pictures(run) || lines::went_on(run) && !alone)
        && panel.jobs_of(run, cx).any(|j| {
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
    let texts = match done && nothing && !coming {
        true => panel.texts_of(run, cx),
        false => Vec::new(),
    };
    // The line of runs that went on by themselves says only that they began.
    let unmade = (lines::went_on(run) && !alone)
        .then(|| unmade(panel.ends_of(run, cx)))
        .flatten();
    // While the user is asked whether it may run, nothing runs.
    let running = running && (alone || panel.asking_request().is_none());
    let promised = running && nothing && panel.saves_pictures(run, cx);
    let live = running.then(|| live(panel, run, cx));
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(panel.tool_line(row, run, cx))
        .children(live.flatten())
        .when((promised || coming) && nothing, |card| {
            // Where the first picture will be.
            let empty = Skeleton::new().size(side);
            let empty = empty.rounded(theme::px_radius(tk::Radius::Medium));
            card.child(
                div()
                    .debug_selector(|| "picture-to-come".into())
                    .child(empty),
            )
        })
        .children(texts.into_iter().map(|(of, text)| text_result(of, text)))
        .when(!pictures.is_empty(), |card| {
            let pieces = attach::pieces_of(&pictures);
            let of = format!("{}-{}", row.key.turn, row.key.part);
            card.child(panel.captioned_pieces(pieces, &captions, &of, cx))
        })
        .when(more > 0, |card| {
            card.child(note(format!("and {more} more in Outputs")))
        })
        .children(unmade.map(note))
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
                            .map(|(i, (_, path, name, mime))| {
                                tile(i, path, name, Kind::of(&mime, ""), cx)
                            }),
                    ),
            )
        })
        .into_any_element()
}

/// A line under the results.
fn note(words: String) -> Div {
    div()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(words)
}

/// What became of runs that ended and made nothing: "5 stopped", "1 failed, 2 stopped".
pub(in crate::assistant) fn unmade(ends: Tally) -> Option<String> {
    let of = |n: u32, what: &str| (n > 0).then(|| format!("{n} {what}"));
    let said: Vec<String> = [of(ends.failed, "failed"), of(ends.cancelled, "stopped")]
        .into_iter()
        .flatten()
        .collect();
    (!said.is_empty()).then(|| said.join(", "))
}

/// What a card shows that changes without the chat. The card is drawn again when this is another.
#[derive(PartialEq)]
pub(super) struct Now {
    live: Option<Live>,
    /// It goes on after its tool has answered.
    alone: bool,
    ends: Tally,
    /// Files its runs saved, files of it that Outputs lists, and runs that made a text.
    made: (usize, usize, usize),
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
                // "step 0 of 1" and "running" say nothing, and take room from the name.
                0 | 1 if now.activity.is_empty() => String::new(),
                0 | 1 => crate::runs::running_words(0, 0, &now.activity),
                total => format!("step {} of {total}", now.step),
            };
            let fraction = (now.total > 1).then(|| now.step as f32 / now.total as f32);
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

/// The run while it goes: node and step, a bar, the time, Stop. Of several runs how many are done, too.
fn live(panel: &AssistantPanel, run: &ToolUse, cx: &mut Cx) -> Option<Div> {
    let now = panel.live_now(run, cx)?;
    let several = run.jobs.len() > 1;
    let me = cx.entity();
    let alone = panel.goes_on_alone(run, cx).then(|| run.jobs.clone());
    Some(
        super::frame()
            .debug_selector(|| "run-live".into())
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
                        transcript::words("run-stop", if several { "Stop All" } else { "Stop" })
                            .on_click(move |_, _, cx| {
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

/// The start of a text the run made, under the values the run was given.
fn text_result(of: String, text: String) -> Div {
    let of = (!of.is_empty()).then(|| div().type_role(tk::TypeRole::UiSmall).child(of));
    transcript::card().children(of).child(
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
    /// The runs of a card that the board still knows, in the order they were begun.
    fn jobs_of<'a>(&self, run: &'a ToolUse, cx: &'a App) -> impl Iterator<Item = &'a JobRun> {
        let board = self.bridge.read(cx).board();
        let ids = run.jobs.iter().map(|j| JobId(j.clone()));
        ids.filter_map(|id| board.job(&id))
    }

    /// Its runs put pictures into Outputs, as far as the workflow tells. A test saves nothing.
    fn saves_pictures(&self, run: &ToolUse, cx: &App) -> bool {
        let graph = self.graph.read(cx);
        run.arguments["test"] != true
            && (self.jobs_of(run, cx)).any(|job| graph.job_saves_pictures(&job.id))
    }

    /// How its runs ended: of this session by the board, which has none of an earlier one.
    pub(in crate::assistant) fn ends_of(&self, run: &ToolUse, cx: &App) -> Tally {
        let mut tally = Tally::default();
        let mut known = self.jobs_of(run, cx).peekable();
        if let (None, Some(queue)) = (known.peek(), &self.queue) {
            return queue.read(cx).ends_of(&run.jobs);
        }
        known
            .filter(|j| !j.live())
            .for_each(|j| tally.add(j.status));
        tally
    }

    /// The run a card tells of: the one that runs, else the next one, else the last.
    fn job_of(&self, run: &ToolUse, cx: &App) -> Option<JobRun> {
        let of = |status| self.jobs_of(run, cx).find(move |j| j.status == status);
        of(JobStatus::Running)
            .or_else(|| self.jobs_of(run, cx).find(|j| j.live()))
            .or_else(|| self.jobs_of(run, cx).last())
            .cloned()
    }

    fn live_now(&self, run: &ToolUse, cx: &App) -> Option<Live> {
        let job = self.job_of(run, cx)?;
        let graph = self.graph.read(cx);
        let titled = |id: &JobId, node: &str| graph.job_node_title(id, node).map(|t| t.to_string());
        let mut now = live_of(&job, titled);
        if run.jobs.len() > 1 {
            let (words, fraction) = self.together(run, &job, cx);
            (now.times, now.fraction) = (words, Some(fraction));
        }
        Some(now)
    }

    /// Whether a card of a run under way, or of one that ended a moment ago, shows something else than when this was asked
    /// last.
    pub(in crate::assistant) fn run_cards_changed(&mut self, cx: &App) -> bool {
        let waits = self.shown.iter().filter(|s| s.state == State::Tool);
        let works = waits.filter_map(|s| {
            let last = s.chat.turns().next_back()?.work().last()?;
            match last {
                Part::Tool(t) if t.state == ToolState::Running && lines::is_run(t) => Some(t),
                _ => None,
            }
        });
        let alone = self.runs_alone().filter(|t| self.just_ran(t, cx));
        let now = works.chain(alone).map(|run| {
            let jobs = || self.jobs_of(run, cx);
            Now {
                live: jobs()
                    .any(JobRun::live)
                    .then(|| self.live_now(run, cx))
                    .flatten(),
                alone: self.goes_on_alone(run, cx),
                ends: self.ends_of(run, cx),
                made: (
                    jobs().map(|j| j.saved).sum(),
                    self.outputs.read(cx).results_of(&run.jobs).len(),
                    jobs().filter(|j| j.text.is_some()).count(),
                ),
            }
        });
        let now: Vec<Now> = now.collect();
        let changed = self.cards.runs != now;
        self.cards.runs = now;
        changed
    }

    /// How far several runs are: "3 of 24 done", what failed, the time so far and the time left.
    fn together(&self, run: &ToolUse, job: &JobRun, cx: &App) -> (Vec<String>, f32) {
        let board = self.bridge.read(cx).board();
        let batch = job.batch.and_then(|tag| board.progress(tag.id));
        let batch = batch.filter(|now| now.total == Some(run.jobs.len() as u32));
        if let Some(now) = batch {
            return (crate::runs::progress_words(&now), now.fraction());
        }
        let all = run.jobs.len();
        let ended = |j: &&String| board.has_ended(&JobId((*j).clone()));
        let done = run.jobs.iter().filter(ended).count();
        (
            vec![format!("{done} of {all} done")],
            done as f32 / all as f32,
        )
    }

    /// The values run `at` of a card was given in place of those of the workflow, as far as they tell it from the others.
    pub(in crate::assistant) fn given_to(
        &self,
        run: &ToolUse,
        at: usize,
        cx: &App,
    ) -> Option<String> {
        let names = self.names(cx);
        // The call says it, also after a restart; of runs made again only the engine knows.
        let sets = match lines::sets_of(run) {
            Some(sets) => sets,
            None => {
                let engine = self.bridge.read(cx).engine()?;
                let of = |id: &String| engine.job_snapshot(&JobId(id.clone()));
                let values = (run.jobs.iter()).map(|id| of(id).map(|j| j.values));
                values.map(Option::unwrap_or_default).collect()
            }
        };
        lines::apart(&sets, at, &names)
    }

    /// The first texts the runs made, each with the values its run was given.
    fn texts_of(&self, run: &ToolUse, cx: &App) -> Vec<(String, String)> {
        let place = |id: &JobId| run.jobs.iter().position(|j| *j == id.0);
        let texts = self.jobs_of(run, cx).filter_map(|j| {
            let text = j.text.clone().filter(|t| !t.trim().is_empty())?;
            let of = place(&j.id).and_then(|at| self.given_to(run, at, cx));
            Some((of.unwrap_or_default(), text))
        });
        texts.take(TEXTS).collect()
    }

    /// Its runs go on though its tool has answered: nobody waits for them, or the user said something meanwhile.
    pub(in crate::assistant) fn goes_on_alone(&self, run: &ToolUse, cx: &App) -> bool {
        run.state == ToolState::Done
            && lines::went_on(run)
            && self.jobs_of(run, cx).any(|j| j.finished.is_none())
    }

    /// Runs of this chat go on without their tool: their cards follow them, for a moment longer than they go.
    pub(in crate::assistant) fn follows_a_run(&self, cx: &App) -> bool {
        self.runs_alone().any(|t| self.just_ran(t, cx))
    }

    fn just_ran(&self, run: &ToolUse, cx: &App) -> bool {
        self.jobs_of(run, cx).any(|j| {
            j.finished
                .is_none_or(|at| at.elapsed() < tk::chat::RESULTS_WITHIN)
        })
    }

    /// Whether Stop leaves runs of this chat that go on by themselves.
    pub(in crate::assistant) fn leaves_runs(&self, cx: &App) -> bool {
        self.runs_alone().any(|t| self.goes_on_alone(t, cx))
    }

    fn runs_alone(&self) -> impl Iterator<Item = &ToolUse> {
        let turns = self.shown.iter().flat_map(|s| s.chat.turns());
        turns.flat_map(|t| &t.parts).filter_map(|p| match p {
            Part::Tool(t) if lines::went_on(t) => Some(t),
            _ => None,
        })
    }

    /// Selects a result in Outputs.
    pub(in crate::assistant) fn show_result(&mut self, path: PathBuf, cx: &mut Cx) {
        self.outputs.update(cx, |o, cx| o.show_file(path, cx));
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, live_of, unmade};
    use crate::runs::{RunBoard, Tally};
    use graft_engine::{JobId, JobStatus, NodeRunState, RunEvent};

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
        // A node without steps says what it does as the status bar says it.
        board.apply(&RunEvent::NodeState {
            job: id.clone(),
            node: "n_base".into(),
            state: NodeRunState::Running {
                step: 0,
                total: 0,
                activity: "start".into(),
            },
        });
        let starts = live_of(board.job(&id).expect("running"), titled);
        assert_eq!(starts.step, "Starting Python");
        // One step of one is no step to speak of.
        board.apply(&RunEvent::NodeState {
            job: id.clone(),
            node: "n_base".into(),
            state: NodeRunState::Running {
                step: 0,
                total: 1,
                activity: "waiting for an answer".into(),
            },
        });
        let one = live_of(board.job(&id).expect("running"), titled);
        assert_eq!(one.step, "waiting for an answer");
        assert_eq!(one.fraction, None);
        // A node that is not named on the canvas goes by its path.
        let other = live_of(board.job(&id).expect("running"), |_, _| None);
        assert_eq!(other.title, "n_base");
    }

    #[test]
    fn runs_that_made_nothing_are_counted() {
        use JobStatus::{Cancelled, Failed, Succeeded};
        let said = |ends: &[JobStatus]| {
            let mut tally = Tally::default();
            ends.iter().for_each(|end| tally.add(*end));
            unmade(tally)
        };
        assert_eq!(said(&[Succeeded, Succeeded]), None);
        assert_eq!(
            said(&[Succeeded, Cancelled, Cancelled]).as_deref(),
            Some("2 stopped")
        );
        assert_eq!(
            said(&[Failed, Cancelled]).as_deref(),
            Some("1 failed, 1 stopped")
        );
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
