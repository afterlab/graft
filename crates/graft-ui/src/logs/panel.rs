//! Log panel state: the filters, the indices of the lines that pass them, follow mode.

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_tokens as tk;
use std::time::SystemTime;

use crate::bridge::{EngineBridge, LogLine, Severity};
use crate::panels::PanelKind;

pub(super) const LEVELS: [Severity; 4] = [
    Severity::Debug,
    Severity::Info,
    Severity::Warn,
    Severity::Error,
];

pub(super) fn level_index(s: Severity) -> usize {
    LEVELS.iter().position(|l| *l == s).unwrap_or(1)
}

pub(super) fn level_name(s: Severity) -> &'static str {
    match s {
        Severity::Debug => "Debug",
        Severity::Info => "Info",
        Severity::Warn => "Warning",
        Severity::Error => "Error",
    }
}

/// A log source as people read it: "doc" is "Workflow", "setup" is "Python setup", a worker's module
/// path keeps its last part. The filter and search still match the source tag itself.
pub(crate) fn source_label(source: &str) -> String {
    let known = match source {
        "doc" => "Workflow",
        "setup" => "Python setup",
        "ui" => "App",
        "engine" => "Engine",
        "models" => "Models",
        "plugins" => "Plugins",
        "approval" => "Approvals",
        "run" => "Run",
        "worker" => "Python worker",
        "memory" => "Memory",
        "recipes" => "Recipes",
        _ => "",
    };
    if !known.is_empty() {
        return known.to_owned();
    }
    crate::display::words(
        source
            .rsplit(['.', ':', '/'])
            .find(|s| !s.is_empty())
            .unwrap_or(source),
    )
}

pub(super) fn level_ink(s: Severity) -> tk::ColorRole {
    match s {
        Severity::Debug => tk::ColorRole::Faint,
        Severity::Info => tk::ColorRole::Muted,
        Severity::Warn => tk::ColorRole::Warn,
        Severity::Error => tk::ColorRole::Error,
    }
}

/// The time of day here, `HH:MM:SS`, as the queue shows it (the log file keeps UTC and says so).
pub(super) fn clock(at: SystemTime) -> String {
    clock_in(at, jiff::tz::TimeZone::system())
}

fn clock_in(at: SystemTime, zone: jiff::tz::TimeZone) -> String {
    jiff::Timestamp::try_from(at).map_or_else(
        |_| String::new(),
        |t| t.to_zoned_datetime(zone).strftime("%H:%M:%S").to_string(),
    )
}

pub struct LogPanel {
    pub(super) focus: FocusHandle,
    pub(super) bridge: Entity<EngineBridge>,
    /// Which levels show (debug lines are off by default).
    pub(super) levels: [bool; 4],
    pub(super) source: Option<String>,
    pub(super) query: String,
    pub(super) search: Option<Entity<InputState>>,
    /// Stick to the newest line; switched off by scrolling up, on again by "Follow".
    pub(super) follow: bool,
    /// Ring positions of the lines that pass the filters.
    pub(super) shown: Vec<usize>,
    pub(super) counts: [usize; 4],
    pub(super) sources: Vec<(String, usize)>,
    pub(super) scroll: UniformListScrollHandle,
    pub(super) notice: Option<String>,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for LogPanel {}

impl LogPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let subscriptions = vec![cx.observe(&bridge, |this, _, cx| {
            this.rebuild(cx);
        })];
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            levels: [false, true, true, true],
            source: None,
            query: String::new(),
            search: None,
            follow: true,
            shown: Vec::new(),
            counts: [0; 4],
            sources: Vec::new(),
            scroll: UniformListScrollHandle::new(),
            notice: None,
            subscriptions,
        };
        panel.rebuild(cx);
        panel
    }

    pub(super) fn search_state(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(state) = &self.search {
            return state.clone();
        }
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search the log"));
        self.subscriptions.push(cx.subscribe_in(
            &state,
            window,
            |this, state, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    this.query = state.read(cx).value().to_string().to_lowercase();
                    this.rebuild(cx);
                }
            },
        ));
        self.search = Some(state.clone());
        state
    }

    fn passes(&self, line: &LogLine) -> bool {
        self.levels[level_index(line.severity)]
            && self.source.as_ref().is_none_or(|s| *s == line.source)
            && (self.query.is_empty()
                || line.message.to_lowercase().contains(&self.query)
                || line.source.to_lowercase().contains(&self.query))
    }

    /// Recompute the visible lines and the counts from the bridge's ring.
    pub(super) fn rebuild(&mut self, cx: &mut Context<Self>) {
        let bridge = self.bridge.read(cx);
        let (mut shown, mut counts, mut sources) =
            (Vec::new(), [0usize; 4], Vec::<(String, usize)>::new());
        for (i, line) in bridge.log().enumerate() {
            counts[level_index(line.severity)] += 1;
            match sources.iter_mut().find(|(s, _)| *s == line.source) {
                Some((_, n)) => *n += 1,
                None => sources.push((line.source.clone(), 1)),
            }
            if self.passes(line) {
                shown.push(i);
            }
        }
        sources.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        self.shown = shown;
        self.counts = counts;
        self.sources = sources;
        if self.follow && !self.shown.is_empty() {
            self.scroll
                .scroll_to_item(self.shown.len() - 1, ScrollStrategy::Bottom);
        }
        cx.notify();
    }

    pub(super) fn toggle_level(&mut self, ix: usize, cx: &mut Context<Self>) {
        self.levels[ix] = !self.levels[ix];
        self.rebuild(cx);
    }

    pub(super) fn set_source(&mut self, source: Option<String>, cx: &mut Context<Self>) {
        self.source = source;
        self.rebuild(cx);
    }

    pub(super) fn set_follow(&mut self, follow: bool, cx: &mut Context<Self>) {
        self.follow = follow;
        if follow {
            self.rebuild(cx);
        } else {
            cx.notify();
        }
    }

    /// The shown lines as plain text, one per line.
    pub(super) fn copy_shown(&mut self, cx: &mut Context<Self>) {
        let bridge = self.bridge.read(cx);
        let text: Vec<String> = self
            .shown
            .iter()
            .filter_map(|&i| bridge.log_line(i))
            .map(|l| {
                format!(
                    "{} {:7} {} {}",
                    clock(l.at),
                    level_name(l.severity),
                    bridge.source_name(&l.source),
                    l.message
                )
            })
            .collect();
        let count = text.len();
        cx.write_to_clipboard(ClipboardItem::new_string(text.join("\n")));
        self.notice = Some(format!("Copied {count} lines."));
        cx.notify();
    }
}

impl Focusable for LogPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for LogPanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Log.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for LogPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(PanelKind::Log.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Log.title()
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_line_shows_the_time_of_day_here() {
        let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(86_400 + 3_723);
        let east = jiff::tz::TimeZone::fixed(jiff::tz::offset(7));
        assert_eq!(super::clock_in(at, east), "08:02:03");
    }
}
