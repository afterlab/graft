//! A run the assistant started: where it is, then what it made. While it goes: the node, its step, a bar, the time and
//! Stop. Then the pictures (a grey shape in their size until they come) and a tile for a sound, a clip or a 3D model;
//! a click opens it in Outputs.

use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::chats::{ToolState, ToolUse};
use graft_engine::JobStatus;
use graft_tokens as tk;
use std::path::PathBuf;

use super::time_left;
use crate::assistant::panel::AssistantPanel;
use crate::assistant::rows::Row;
use crate::assistant::{lines, transcript};
use crate::icons::{Icon, icon};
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
            Kind::Model => Icon::Cube,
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
    let running = run.state == ToolState::Running;
    let results = match run.state {
        ToolState::Done => panel.outputs.read(cx).results_of(&run.jobs),
        _ => Vec::new(),
    };
    let (pictures, others): (Vec<_>, Vec<_>) = results
        .into_iter()
        .partition(|(_, name, mime)| Kind::of(mime, name) == Kind::Picture);
    let pictures: Vec<PathBuf> = pictures.into_iter().map(|(path, ..)| path).collect();
    // The run made something, and its files have not been listed yet.
    let coming = run.state == ToolState::Done
        && pictures.is_empty()
        && others.is_empty()
        && panel.job_of(run, cx).is_some_and(|j| j.outputs > 0);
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
        .when(!pictures.is_empty(), |card| {
            card.child(transcript::picture_row(&pictures, &row.key.turn))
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

/// The run while it goes: node and step, a bar, the time, Stop.
fn live(panel: &AssistantPanel, run: &ToolUse, cx: &mut Cx) -> Option<Div> {
    let job = panel.job_of(run, cx)?;
    let mut line = None;
    let (title, step, fraction) = match job.running() {
        Some(now) => {
            let title = panel
                .graph
                .read(cx)
                .job_node_title(&now.job, &now.node)
                .map_or(now.node.clone(), |t| t.to_string());
            let step = match now.total {
                0 => now.activity.clone(),
                total => format!("step {} of {total}", now.step),
            };
            let fraction = (now.total > 0).then(|| now.step as f32 / now.total as f32);
            if let Some(ms) = now.eta_ms {
                line = Some(time_left(ms.div_ceil(1000)));
            }
            (title, step, fraction)
        }
        None if job.status == JobStatus::Queued => {
            ("Waiting its turn".to_owned(), String::new(), None)
        }
        None => ("Getting ready".to_owned(), String::new(), None),
    };
    let spent = job
        .elapsed_ms()
        .map(|ms| lines::seconds(ms as f64 / 1000.0));
    let times: Vec<String> = [spent, line].into_iter().flatten().collect();
    let me = cx.entity();
    Some(
        super::frame()
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().truncate().child(title))
                    .child(
                        div()
                            .flex_none()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(step),
                    )
                    .child(
                        transcript::words("run-stop", "Stop")
                            .on_click(move |_, _, cx| me.update(cx, |this, cx| this.stop(cx))),
                    ),
            )
            .child(match fraction {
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
                    .child(times.join(" · ")),
            ),
    )
}

/// A result that is not a picture: its kind and name, and a click that shows it in Outputs.
fn tile(ix: usize, path: PathBuf, name: String, kind: Kind, cx: &mut Cx) -> Stateful<Div> {
    let (me, shown) = (cx.entity(), path.clone());
    div()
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
        })
}

impl AssistantPanel {
    /// The job a run card is about: the first of the tool's runs the board still knows.
    fn job_of(&self, run: &ToolUse, cx: &App) -> Option<crate::runs::JobRun> {
        let board = self.bridge.read(cx).board();
        let mut jobs = board
            .jobs()
            .filter(|j| run.jobs.iter().any(|id| *id == j.id.0));
        jobs.next().cloned()
    }

    /// Selects a result in Outputs.
    pub(in crate::assistant) fn show_result(&mut self, path: PathBuf, cx: &mut Cx) {
        self.outputs.update(cx, |o, cx| o.show_file(path, cx));
    }
}

#[cfg(test)]
mod tests {
    use super::Kind;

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
