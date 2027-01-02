//! The panel: which talk it shows, what came of it, and the few things it keeps beside the chat itself (what is
//! unfolded, how long a thought took, what a turn changed, messages that were not sent).

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::live_region::LiveRegion;
use gpui_kit::component::message_scroller::{MessageScroller, MessageScrollerState};
use gpui_kit::component::text::TextViewState;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::chats::{Draft, End, Entry, Part, ToolState, ToolUse, Turn};
use graft_assistant::models::Picked;
use graft_assistant::{Assistant, Event, Snapshot, State, Talk};
use graft_graph::GraphDoc;
use graft_tokens as tk;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use super::attach::{Dragged, Facts, Look};
use super::cards::Cards;
use super::composer::{Composer, together};
use super::history::{Divider, History};
use super::models::{Hub, HubEvent};
use super::rows::{self, Block, Key, Kind, Row};
use super::{attach, lines, links, room, slots, transcript};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::canvas::assist::Names;
use crate::canvas::{CanvasEvent, CanvasView};
use crate::icons::{Icon, icon};
use crate::panels::PanelKind;
use crate::runs::QueuePanel;
use crate::theme::{self, StyledExt as _};
use crate::viewer::OutputsPanel;

/// A text of the chat in its view, and the text of the chat it shows (without its links).
struct Shown {
    state: Entity<TextViewState>,
    given: String,
    /// Node titles in it are links: when the text is complete.
    linked: bool,
}

pub struct AssistantPanel {
    /// The messages: the arrow keys move between them.
    focus: FocusHandle,
    pub(super) bridge: Entity<EngineBridge>,
    pub(super) graph: Entity<CanvasView>,
    pub(super) outputs: Entity<OutputsPanel>,
    /// What became of the runs of earlier sessions.
    pub(crate) queue: Option<Entity<QueuePanel>>,
    pub(super) assistant: Option<Assistant>,
    /// The chat on screen: one of the workflow on screen.
    pub(super) talk: Option<Talk>,
    listen: Option<Task<()>>,
    /// The chat as it is shown: one for the panel and all its rows.
    pub(super) shown: Option<Rc<Snapshot>>,
    pub(super) rows: Vec<Row>,
    /// The items of the list: the rows, turn by turn.
    pub(super) blocks: Vec<Block>,
    /// The turn that was sent while this chat was on screen: it fills the view (`room`).
    pub(super) fresh: Option<String>,
    pub(super) scroll: Entity<MessageScrollerState>,
    texts: HashMap<Key, Shown>,
    /// What the user unfolded.
    pub(super) open: HashSet<Key>,
    pub(super) composer: Composer,
    /// Questions, plans and answers.
    pub(super) cards: Cards,
    /// The list of chats, beside the chat or over it.
    pub(super) history: History,
    /// The panel's width, as it was drawn last: the list of chats stands beside the chat in a wide one.
    pub(super) width: Rc<Cell<Pixels>>,
    /// Its height, and the height the messages have, as they were drawn last.
    pub(super) height: Rc<Cell<Pixels>>,
    pub(super) view: Rc<Cell<Pixels>>,
    /// What is known of the files that are shown, and the one that is shown large.
    pub(super) facts: RefCell<HashMap<PathBuf, Facts>>,
    pub(super) look: Option<Look>,
    /// Files are dragged over the panel: what it says to them.
    pub(super) dragged: Option<Dragged>,
    /// Messages not sent yet, by chat: the text, the pictures and the nodes named.
    drafts: HashMap<String, Draft>,
    /// What the box gets at the next draw: it needs the window.
    restore: Option<Draft>,
    /// The model that would answer, or why there is none. None: not known yet.
    pub(super) model: Option<Result<Arc<Picked>, String>>,
    /// What this PC has, what downloads, the picker: see `models`.
    pub(super) hub: Entity<Hub>,
    asked: bool,
    /// A stored chat is being read.
    opening: bool,
    /// Since when the state is what it is.
    pub(super) since: Instant,
    /// When a thought began, and how long it took once it was over.
    thoughts: HashMap<Key, (Instant, Option<f64>)>,
    /// The workflow before the turn that goes on.
    before: Option<Arc<GraphDoc>>,
    /// What each turn changed, in words.
    pub(super) changed: HashMap<String, String>,
    hovered: Option<String>,
    /// What was copied a moment ago.
    pub(super) copied: Option<String>,
    /// The message the arrow keys are on.
    pub(super) at: Option<String>,
    /// What a screen reader hears, and whether at once.
    pub(super) said: (String, bool),
    /// Every announcement in order, also those a newer one replaced before anybody looked.
    #[cfg(test)]
    pub(super) heard: Vec<String>,
    /// How often it took the chat from its talk.
    #[cfg(test)]
    pub(super) copies: Cell<usize>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for AssistantPanel {}

impl AssistantPanel {
    pub fn new(
        bridge: Entity<EngineBridge>,
        graph: Entity<CanvasView>,
        outputs: Entity<OutputsPanel>,
        cx: &mut Context<Self>,
    ) -> Self {
        attach::be_target(cx.entity().downgrade(), cx);
        let subscriptions = vec![
            cx.subscribe(&graph, |this, _, event: &CanvasEvent, cx| {
                if matches!(event, CanvasEvent::WorkflowsChanged) {
                    this.follow(cx);
                }
            }),
            cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
                use graft_core::EngineEvent as E;
                let draws = match &*event.0 {
                    // The card of a preparation goes on after the turn is over.
                    E::Preparation { .. } => true,
                    // Many a second while something runs: only the cards of runs show any of it.
                    E::Run { .. }
                    | E::Memory { .. }
                    | E::Storage { .. }
                    | E::ModelDownload { .. } => this.run_cards_changed(cx),
                    _ => {
                        this.shown.as_ref().is_some_and(|s| s.state == State::Tool)
                            || this.follows_a_run(cx)
                    }
                };
                if draws {
                    cx.notify();
                }
            }),
            // What a run made is in Outputs a moment after the run has told of it.
            cx.observe(&outputs, |this, _, cx| {
                if this.run_cards_changed(cx) {
                    cx.notify();
                }
            }),
        ];
        let engine = bridge.read(cx).engine().cloned();
        let data = engine.as_ref().map(|e| e.config.data_dir.clone());
        let enabled = |e: &Arc<graft_core::LocalEngine>| e.config.assistant.enabled;
        let assistant = engine.filter(enabled).map(|e| super::shared(&e, cx));
        let hub = cx.new(|cx| Hub::new(bridge.clone(), assistant.clone(), cx));
        let mut subscriptions = subscriptions;
        subscriptions.extend([
            cx.observe(&hub, |_, _, cx| cx.notify()),
            cx.subscribe(&hub, |this, _, event: &HubEvent, cx| match event {
                // Another model: asked again, and the first screen goes when it is here.
                HubEvent::Chosen => {
                    this.model = None;
                    this.asked = false;
                    cx.notify();
                }
                HubEvent::PythonReady => this.after_setup(cx),
            }),
        ]);
        Self {
            focus: cx.focus_handle().tab_index(2).tab_stop(true),
            bridge,
            graph,
            outputs,
            queue: None,
            assistant,
            talk: None,
            listen: None,
            shown: None,
            rows: Vec::new(),
            blocks: Vec::new(),
            fresh: None,
            scroll: cx.new(|cx| MessageScrollerState::new(0, cx)),
            texts: HashMap::new(),
            open: HashSet::new(),
            composer: Composer::default(),
            cards: Cards::new(cx),
            history: History::in_data_dir(data.as_deref()),
            width: Rc::new(Cell::new(Pixels::ZERO)),
            height: Rc::new(Cell::new(Pixels::ZERO)),
            view: Rc::new(Cell::new(Pixels::ZERO)),
            facts: RefCell::default(),
            look: None,
            dragged: None,
            drafts: HashMap::new(),
            restore: None,
            model: None,
            hub,
            asked: false,
            opening: false,
            since: Instant::now(),
            thoughts: HashMap::new(),
            before: None,
            changed: HashMap::new(),
            hovered: None,
            copied: None,
            at: None,
            said: Default::default(),
            #[cfg(test)]
            heard: Vec::new(),
            #[cfg(test)]
            copies: Cell::default(),
            _subscriptions: subscriptions,
        }
    }

    /// New chat and the list of chats, at the right end of the region's header.
    pub fn header_actions(panel: &Entity<Self>) -> Vec<AnyElement> {
        let (new, list) = (panel.clone(), panel.clone());
        vec![
            transcript::press("assistant-new-chat", Icon::Plus, "New chat")
                .tab_index(0)
                .on_click(move |_, window, cx| new.update(cx, |this, cx| this.new_chat(window, cx)))
                .into_any_element(),
            transcript::press("assistant-chats", Icon::Clock, "Chats")
                .tab_index(0)
                .on_click(move |_, _, cx| list.update(cx, slots::chats))
                .into_any_element(),
        ]
    }

    // ---- which talk ----------------------------------------------------------------------------

    /// Shows the chat the workflow on screen shows.
    pub(super) fn follow(&mut self, cx: &mut Context<Self>) {
        cx.notify();
        let Some(doc) = self.graph.read(cx).current_doc() else {
            return;
        };
        if self.opens_a_template() {
            return;
        }
        let Some(assistant) = self.assistant.clone() else {
            return;
        };
        let Some(talk) = assistant.talk(&doc) else {
            return;
        };
        if self.talk.as_ref() != Some(&talk) {
            self.switch(talk, cx);
        }
        // A chat of this workflow was chosen in the list while its tab was still to open.
        self.open_pending_chat(cx);
    }

    /// Shows another chat. What the box holds stays with the chat it was written in, and comes back with it.
    pub(super) fn switch(&mut self, talk: Talk, cx: &mut Context<Self>) {
        if let Some(old) = &self.talk {
            let draft = match self.composer.editing.is_some() {
                true => Draft::default(),
                false => self.draft(cx),
            };
            self.drafts.insert(old.chat_id(), draft);
            self.composer.editing = None;
        }
        let id = talk.chat_id();
        self.show(talk, cx);
        self.restore = Some(self.drafts.remove(&id).unwrap_or_default());
    }

    /// The assistant is opening a template: its tab is there a moment before the talk belongs to it.
    fn opens_a_template(&self) -> bool {
        let tool = self.talk.as_ref().and_then(Talk::running_tool);
        tool.is_some_and(|name| name == "open_template")
    }

    fn show(&mut self, talk: Talk, cx: &mut Context<Self>) {
        // First the events, then the snapshot: nothing is missed.
        let events = talk.events();
        self.talk = Some(talk);
        self.shown = None;
        self.rows.clear();
        self.blocks.clear();
        self.fresh = None;
        self.facts.borrow_mut().clear();
        self.texts.clear();
        self.thoughts.clear();
        self.open.clear();
        (self.at, self.hovered, self.before) = (None, None, None);
        self.scroll.update(cx, |s, cx| s.reset(0, cx));
        self.listen = Some(cx.spawn(async move |this, cx| {
            while let Ok(event) = events.recv().await {
                if let Some(wait) = cx.update(crate::pace::until_beat) {
                    cx.background_executor().timer(wait).await;
                }
                let mut moved = matches!(event, Event::Moved(_));
                while let Ok(event) = events.try_recv() {
                    moved |= matches!(event, Event::Moved(_));
                }
                let took = this.update(cx, |this, cx| {
                    if moved {
                        // The chat went on to another workflow: what it changes is counted from there.
                        this.before_turn(cx);
                    }
                    this.refresh(cx);
                    this.follow(cx);
                });
                if took.is_err() {
                    break;
                }
                cx.background_executor().timer(tk::chat::EVERY).await;
            }
        }));
        self.refresh(cx);
    }

    /// Asks which model would answer.
    fn look_for_model(&mut self, cx: &mut Context<Self>) {
        let Some(assistant) = self.assistant.clone() else {
            return;
        };
        self.asked = true;
        self.hub.update(cx, |hub, cx| hub.look(cx));
        crate::rt::call(
            cx,
            async move { assistant.model().await },
            |this, model, cx| {
                this.model = Some(model);
                cx.notify();
            },
        );
    }

    // ---- what came of it -----------------------------------------------------------------------

    fn snapshot(&self, talk: &Talk) -> Snapshot {
        #[cfg(test)]
        self.copies.set(self.copies.get() + 1);
        talk.snapshot()
    }

    /// Takes the talk as it is now.
    pub(super) fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(talk) = self.talk.clone() else {
            return;
        };
        let mut now = self.snapshot(&talk);
        let was = self.shown.take();
        let kind = std::mem::discriminant::<State>;
        if was.as_ref().map(|s| kind(&s.state)) != Some(kind(&now.state)) {
            self.since = Instant::now();
            if matches!(now.state, State::Reading { .. }) {
                // "Thinking" becomes "Reading the workflow" also when no step tells of it.
                cx.spawn(async move |this, cx| {
                    cx.background_executor()
                        .timer(tk::chat::READING_SHOWN_AFTER)
                        .await;
                    this.update(cx, |_, cx| cx.notify()).ok();
                })
                .detach();
            }
        }
        self.clock_thoughts(&now);
        self.sum_up(was.as_deref(), &now, cx);
        if let Some(was) = &was {
            self.announce(was, &now, cx);
            let last = |s: &Snapshot| s.chat.turns().next_back().map(|t| t.id.clone());
            if last(was) != last(&now) && now.state != State::Idle {
                self.fresh = last(&now);
            }
            if was.state != State::Idle && now.state == State::Idle {
                self.know_sign_in(&now, cx);
            }
            if now.state == State::Idle && self.composer.stopped.take() == Some(talk.chat_id()) {
                // The user's own Stop: what was not read goes back into the box, before what is written there.
                let back = talk.take_waiting();
                if !back.is_empty() {
                    now = self.snapshot(&talk);
                    let here = self.restore.take().unwrap_or_else(|| self.draft(cx));
                    let all = back.into_iter().chain([here]);
                    self.restore = Some(all.fold(Draft::default(), together));
                }
            }
        }
        self.shown = Some(Rc::new(now));
        self.watch_work(cx);
        self.keep_list(cx);
        self.lay_out(cx);
        self.stream(cx);
        cx.notify();
    }

    /// Gives the list the rows the chat has now.
    pub(super) fn lay_out(&mut self, cx: &mut Context<Self>) {
        let Some(now) = &self.shown else { return };
        let new = rows::rows_with(now, &self.open, &self.cards.answered);
        let blocks = rows::blocks(&new);
        let (gone, come) = rows::difference(&self.blocks, &blocks, |a, b| a.turn == b.turn);
        // The turns that stay and have other rows now.
        let was: HashMap<&str, &[Row]> = (self.blocks.iter())
            .map(|b| (b.turn.as_str(), &self.rows[b.rows.clone()]))
            .collect();
        let moved: Vec<usize> = (0..blocks.len())
            .filter(|ix| {
                let b = &blocks[*ix];
                was.get(b.turn.as_str())
                    .is_some_and(|rows| **rows != new[b.rows.clone()])
            })
            .collect();
        self.rows = new;
        self.blocks = blocks;
        self.scroll.update(cx, |scroll, cx| {
            if !gone.is_empty() || come > 0 {
                scroll.splice(gone, come, cx);
            }
            for ix in moved {
                scroll.remeasure_items(ix..ix + 1, cx);
            }
        });
    }

    /// Hands each text that has a view what was written since.
    fn stream(&mut self, cx: &mut Context<Self>) {
        let Some(now) = &self.shown else { return };
        let mut grown = Vec::new();
        for (ix, row) in self.rows.iter().enumerate() {
            let Some(Entry::Turn(turn)) = now.chat.entries.get(row.entry) else {
                continue;
            };
            let Some(view) = self.texts.get_mut(&row.key) else {
                continue;
            };
            let text = match turn.parts.get(row.key.part) {
                Some(Part::Text { text } | Part::Thinking { text }) => text,
                _ => continue,
            };
            if view.linked {
                if turn.end.is_some() && *text == view.given {
                    continue;
                }
                // Continue after a stop: the answer grows again, without its links until it is over. When it went on
                // and ended between two looks, the whole rest comes at once and the next draw links it again.
                view.state.update(cx, |s, cx| s.set_text(text, cx));
                view.given.clone_from(text);
                view.linked = false;
                grown.push(ix);
                continue;
            }
            if *text == view.given {
                continue;
            }
            match text.strip_prefix(&view.given) {
                Some(more) => view.state.update(cx, |s, cx| s.push_str(more, cx)),
                None => view.state.update(cx, |s, cx| s.set_text(text, cx)),
            }
            view.given.clone_from(text);
            grown.push(ix);
        }
        // An item out of sight is not measured again by itself.
        let mut grown: Vec<usize> = grown.into_iter().filter_map(|r| self.block_of(r)).collect();
        grown.dedup();
        self.scroll.update(cx, |scroll, cx| {
            if scroll.is_scrolled_up() {
                for ix in grown {
                    scroll.remeasure_items(ix..ix + 1, cx);
                }
            }
        });
    }

    /// The item of the list that row `row` is in.
    fn block_of(&self, row: usize) -> Option<usize> {
        self.blocks.iter().position(|b| b.rows.contains(&row))
    }

    /// Item `ix` of the list: a turn, with the room under the last one.
    fn block(&mut self, ix: usize, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let Some(block) = self.blocks.get(ix).cloned() else {
            return div().into_any_element();
        };
        let last = ix + 1 == self.blocks.len();
        let fresh = self.fresh.as_ref() == Some(&block.turn);
        let view = self.view.get();
        // The space over the first one is the list's.
        let over = match ix {
            0 => theme::px_space(tk::Space::M),
            _ => px(0.0),
        };
        let rows: Vec<AnyElement> = block.rows.map(|r| self.row(r, window, cx)).collect();
        div()
            .w_full()
            .flex()
            .flex_col()
            .children(rows)
            .when(last, |b| {
                b.debug_selector(|| "assistant-newest".into())
                    .child(div().debug_selector(|| "assistant-end".into()))
                    .pb(room::under(view))
            })
            .when(last && fresh, |b| b.min_h(room::whole(view, over)))
            .into_any_element()
    }

    /// What each text view was handed, and whether its node titles are links.
    #[cfg(test)]
    pub(super) fn shown_texts(&self) -> Vec<(String, bool)> {
        self.texts
            .values()
            .map(|v| (v.given.clone(), v.linked))
            .collect()
    }

    /// The view of a text, made when its row is first drawn. Titles of nodes become links when the turn is over.
    pub(super) fn text(
        &mut self,
        row: &Row,
        text: &str,
        complete: bool,
        cx: &mut Context<Self>,
    ) -> Entity<TextViewState> {
        let links_now = complete && !self.texts.get(&row.key).is_some_and(|v| v.linked);
        let with_links = links_now.then(|| links::with_nodes(text, &self.names(cx).all()));
        let view = self.texts.entry(row.key.clone()).or_insert_with(|| {
            let first = with_links.as_deref().unwrap_or(text);
            Shown {
                state: cx.new(|cx| TextViewState::markdown(first, cx)),
                given: text.to_owned(),
                linked: with_links.is_some(),
            }
        });
        if let Some(linked) = with_links.filter(|_| !view.linked) {
            if linked != view.given {
                view.state.update(cx, |s, cx| s.set_text(&linked, cx));
            }
            view.linked = true;
        }
        view.state.clone()
    }

    fn clock_thoughts(&mut self, now: &Snapshot) {
        let Some(turn) = now.chat.turns().next_back() else {
            return;
        };
        let last = turn.work().len().saturating_sub(1);
        for (part, p) in turn.parts.iter().enumerate() {
            if !matches!(p, Part::Thinking { .. }) {
                continue;
            }
            let on = part == last && now.state == State::Thinking;
            let key = Key {
                turn: turn.id.clone(),
                kind: Kind::Thinking,
                part,
            };
            match self.thoughts.get_mut(&key) {
                None if on => {
                    self.thoughts.insert(key, (Instant::now(), None));
                }
                Some((since, took @ None)) if !on => *took = Some(since.elapsed().as_secs_f64()),
                _ => {}
            }
        }
    }

    /// What an answer says of the sign-in of the program that gave it: nobody asks the program for it.
    fn know_sign_in(&mut self, now: &Snapshot, cx: &mut Context<Self>) {
        let Some(end) = now.chat.turns().next_back().and_then(|t| t.end.as_ref()) else {
            return;
        };
        let asked = match &self.model {
            Some(Ok(model)) => model.agent,
            _ => None,
        };
        let known = match (end, asked) {
            (End::Failed(f), _) => match f.help {
                graft_assistant::chats::Help::SignIn(agent) => Some((agent, false)),
                _ => None,
            },
            // The newest turn may be another model's: it says who answered.
            (End::Answered, Some(agent)) => {
                let by = now.chat.turns().next_back().map(|t| t.model.as_str());
                (by == Some(agent.title())).then_some((agent, true))
            }
            _ => None,
        };
        if let Some((agent, signed_in)) = known {
            self.hub
                .update(cx, |hub, cx| hub.know_sign_in(agent, signed_in, cx));
        }
    }

    pub(super) fn thought_for(&self, key: &Key) -> Option<f64> {
        self.thoughts.get(key)?.1
    }

    /// Remembers the workflow as the turn found it.
    pub(super) fn before_turn(&mut self, cx: &App) {
        self.before = Some(self.names(cx).doc);
    }

    /// At the end of a turn: what it changed.
    fn sum_up(&mut self, was: Option<&Snapshot>, now: &Snapshot, cx: &App) {
        let ran = was.is_some_and(|s| s.state != State::Idle);
        if !ran || now.state != State::Idle {
            return;
        }
        let (Some(turn), Some(before)) = (now.chat.turns().next_back(), self.before.take()) else {
            return;
        };
        let names = self.names(cx);
        if turn.changes > 0 {
            let what = lines::changed(&before, &names.doc, &names);
            self.changed.insert(turn.id.clone(), what);
        }
    }

    /// What a screen reader hears: that an answer began and ended, each tool once, questions and failures.
    fn announce(&mut self, was: &Snapshot, now: &Snapshot, cx: &App) {
        let mut said = Vec::new();
        let mut loud = false;
        if was.state == State::Idle && now.state != State::Idle {
            said.push("The assistant is answering".to_owned());
        }
        fn tools(s: &Snapshot) -> impl Iterator<Item = &ToolUse> {
            let turn = s.chat.turns().next_back();
            let parts = turn.into_iter().flat_map(|t| t.parts.iter());
            parts.filter_map(|p| match p {
                Part::Tool(t) if !matches!(t.state, ToolState::Writing | ToolState::Running) => {
                    Some(t)
                }
                _ => None,
            })
        }
        let same = was.chat.turns().next_back().map(|t| &t.id)
            == now.chat.turns().next_back().map(|t| &t.id);
        let heard = if same { tools(was).count() } else { 0 };
        let names = self.names(cx);
        for tool in tools(now).skip(heard) {
            said.push(lines::line(tool, &names, false));
        }
        said.extend(messages(was, now));
        if matches!(now.state, State::Question(_)) && !matches!(was.state, State::Question(_)) {
            said.push("The assistant asks you something".to_owned());
            loud = true;
        }
        if was.state != State::Idle && now.state == State::Idle {
            match now.chat.turns().next_back().and_then(|t| t.end.as_ref()) {
                Some(End::Failed(failure)) => {
                    said.push(failure.message.clone());
                    loud = true;
                }
                Some(End::Repeated { message }) => said.push(message.clone()),
                Some(End::Limit) => said.push("This is taking long. Go on?".to_owned()),
                Some(End::Stopped) => said.push("Stopped".to_owned()),
                _ => said.push("The answer is finished".to_owned()),
            }
        }
        if !said.is_empty() {
            self.said = (said.join(". "), loud);
            #[cfg(test)]
            self.heard.push(self.said.0.clone());
        }
    }

    pub(super) fn names(&self, cx: &App) -> Names {
        self.graph.read(cx).names()
    }

    #[cfg(test)]
    pub(super) fn messages_focus(&self) -> FocusHandle {
        self.focus.clone()
    }

    /// The model picker is open: the keys of the box leave its keys alone.
    pub(super) fn picker_open(&self, cx: &App) -> bool {
        self.hub.read(cx).picker.is_some()
    }

    pub(super) fn turn(&self, id: &str) -> Option<&Turn> {
        self.shown.as_ref()?.chat.turns().find(|t| t.id == id)
    }

    /// More came after this part of its turn, or will.
    pub(super) fn goes_on(&self, row: &Row) -> bool {
        self.turn(&row.key.turn).is_some_and(|t| {
            let later = t.parts.iter().skip(row.key.part + 1);
            t.end.is_none() || later.into_iter().any(|p| matches!(p, Part::Tool(_)))
        })
    }

    // ---- what the user does --------------------------------------------------------------------

    pub(super) fn go_on(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.before_turn(cx);
        if let Some(talk) = &self.talk {
            talk.go_on();
        }
        self.refresh(cx);
        self.scroll.update(cx, |s, cx| s.scroll_to_end(cx));
        self.focus_box(window, cx);
    }

    /// Python was set up from the card of an answer that stopped for it: that answer goes on by itself.
    fn after_setup(&mut self, cx: &mut Context<Self>) {
        let Some(talk) = self.talk.clone() else {
            return;
        };
        let s = self.snapshot(&talk);
        let stopped_for_it = s.chat.turns().next_back().is_some_and(|t| {
            matches!(&t.end, Some(End::Failed(f)) if f.help == graft_assistant::chats::Help::SetUp)
        });
        if s.state == State::Idle && stopped_for_it {
            self.before_turn(cx);
            talk.go_on();
            self.refresh(cx);
        }
    }

    /// An empty chat of the workflow on screen, at once; an answer that goes on goes on in its own chat.
    pub(super) fn new_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(assistant), Some(doc)) =
            (self.assistant.clone(), self.graph.read(cx).current_doc())
        else {
            return;
        };
        if let Some(talk) = assistant.new_chat(&doc) {
            self.switch(talk, cx);
        }
        self.focus_box(window, cx);
    }

    /// A stored chat in the workflow on screen (read-only when it is of another one).
    pub(super) fn open_chat(&mut self, id: &str, cx: &mut Context<Self>) {
        let (Some(assistant), Some(doc)) =
            (self.assistant.clone(), self.graph.read(cx).current_doc())
        else {
            return;
        };
        if self.talk.as_ref().is_some_and(|t| t.chat_id() == id) {
            return;
        }
        let id = id.to_owned();
        // It reads a file. What was shown gives way at once.
        self.opening = true;
        cx.notify();
        crate::rt::call(
            cx,
            async move { assistant.open_chat(&doc, &id) },
            |this, opened, cx| {
                this.opening = false;
                match opened {
                    Ok(talk) => this.switch(talk, cx),
                    Err(e) => {
                        tracing::warn!("the chat was not opened: {e}");
                        this.refresh(cx);
                    }
                }
                this.scroll.update(cx, |s, cx| s.scroll_to_end(cx));
            },
        );
    }

    pub(super) fn show_nodes(&mut self, ids: &[String], cx: &mut Context<Self>) {
        self.graph
            .update(cx, |canvas, cx| canvas.show_nodes(ids, cx));
    }

    /// Opens or folds a line. What was clicked stays where it is, also while an answer grows below it.
    pub(super) fn unfold(&mut self, key: &Key, cx: &mut Context<Self>) {
        if !self.open.remove(key) {
            self.open.insert(key.clone());
        }
        self.scroll.update(cx, |scroll, cx| {
            let top = scroll.logical_scroll_top();
            scroll.scroll_to_offset(top, cx);
        });
        self.lay_out(cx);
        cx.notify();
    }

    pub(super) fn hover(&mut self, turn: &str, over: bool, cx: &mut Context<Self>) {
        let is = self.hovers(turn);
        if over && !is {
            self.hovered = Some(turn.to_owned());
        } else if !over && is {
            self.hovered = None;
        } else {
            return;
        }
        cx.notify();
    }

    pub(super) fn hovers(&self, turn: &str) -> bool {
        self.hovered.as_deref() == Some(turn)
    }

    /// The message the arrow keys are on, while the messages have the keyboard: the newest one at first.
    pub(super) fn marked(&self, window: &Window) -> Option<&String> {
        let keys = self.focus.is_focused(window) && window.last_input_was_keyboard();
        let last = || Some(&self.shown.as_ref()?.chat.turns().next_back()?.id);
        self.at.as_ref().or_else(last).filter(|_| keys)
    }

    fn key(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if !self.focus.is_focused(window) {
            return;
        }
        let turns: Vec<String> = {
            let turns = self.shown.iter().flat_map(|s| s.chat.turns());
            turns.map(|t| t.id.clone()).collect()
        };
        let last = turns.len().saturating_sub(1);
        let at = self
            .at
            .as_ref()
            .and_then(|id| turns.iter().position(|t| t == id));
        let at = at.unwrap_or(last);
        let to = match event.keystroke.key.as_str() {
            "up" => at.saturating_sub(1),
            "down" if at == last => return self.focus_box(window, cx),
            "down" => at + 1,
            "home" => 0,
            "end" => last,
            "escape" => return self.focus_box(window, cx),
            _ => return,
        };
        cx.stop_propagation();
        let Some(id) = turns.get(to) else { return };
        self.at = Some(id.clone());
        if let Some(ix) = self.blocks.iter().position(|b| b.turn == *id) {
            self.scroll.update(cx, |scroll, cx| match to == last {
                true => scroll.scroll_to_end(cx),
                false => {
                    scroll.scroll_to_item(ix, cx);
                }
            });
        }
        cx.notify();
    }

    // ---- drawing -------------------------------------------------------------------------------

    /// What fits the moment, for a chat with nothing in it.
    pub(super) fn starters(&self, cx: &App) -> Vec<(Icon, &'static str)> {
        let newest = self.bridge.read(cx).board().jobs().next();
        let failed = newest.is_some_and(|j| j.status == graft_engine::JobStatus::Failed);
        let mut all = Vec::new();
        if failed {
            all.push((Icon::Warning, "Fix the last error"));
        }
        if self.graph.read(cx).is_empty() {
            all.extend([
                (Icon::Image, "Make a picture from a text"),
                (Icon::Fit, "Upscale a photo"),
                (Icon::Play, "Make a short video from a photo"),
            ]);
        } else {
            all.extend([
                (Icon::Workflow, "Explain this workflow"),
                (Icon::Bolt, "Make it faster"),
            ]);
        }
        all.truncate(3);
        all
    }

    fn empty(&self, cx: &mut Context<Self>) -> AnyElement {
        let starters = self
            .starters(cx)
            .into_iter()
            .enumerate()
            .map(|(i, (glyph, text))| {
                div()
                    .id(("assistant-starter", i))
                    .role(Role::Button)
                    .aria_label(text)
                    .tab_index(1)
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .py(theme::px_space(tk::Space::S))
                    .px(theme::px_space(tk::Space::M))
                    .rounded(theme::px_radius(tk::Radius::Medium))
                    .border_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme::color(tk::ColorRole::SurfaceRaised)))
                    .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
                    .type_role(tk::TypeRole::Ui)
                    .child(icon(glyph, tk::Size::ChatIcon, tk::ColorRole::Muted))
                    .child(div().flex_1().min_w_0().child(text))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.fill(text.into(), window, cx);
                        this.focus_box(window, cx);
                    }))
            });
        let inside = div()
            .w_full()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::L))
            .child(
                div()
                    .type_role(tk::TypeRole::NodeTitle)
                    .text_center()
                    .child("What would you like to make?"),
            )
            .child(
                div()
                    .w_full()
                    .max_w(theme::px_size(tk::Size::PanelMinWidth))
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::S))
                    .children(starters),
            );
        transcript::centred("assistant-welcome", inside)
    }

    /// In place of the box under a chat whose workflow is not open: why it cannot go on, and how it can.
    fn read_only_note(&self, cx: &mut Context<Self>) -> Div {
        transcript::card()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(transcript::card_text(
                "The workflow of this chat is not open: its file is gone, or it was never saved. The chat can be read here.",
            ))
            .child(
                div().flex().child(
                    transcript::words("assistant-continue-here", "Continue in this workflow")
                        .on_click(cx.listener(|this, _, _, cx| this.continue_here(cx))),
                ),
            )
    }

    fn messages(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let me = cx.entity();
        let surface = theme::color(tk::ColorRole::Surface);
        let flat = StyleRefinement::default().px(px(0.0)).pb(px(0.0));
        let ends = StyleRefinement::default()
            .pt(theme::px_space(tk::Space::M))
            .pb(px(0.0));
        div()
            .id("assistant-messages")
            .role(Role::List)
            .aria_label("Messages")
            .track_focus(&self.focus)
            .size_full()
            .on_key_down(cx.listener(Self::key))
            .child(
                MessageScroller::new(
                    "assistant-list",
                    self.scroll.clone(),
                    move |ix, window, cx| me.update(cx, |this, cx| this.block(ix, window, cx)),
                )
                .with_row_style(flat)
                .with_list_style(ends)
                .with_bottom_fade(surface)
                .with_jump_button_label("Go to the newest message"),
            )
    }
}

/// What became of the user's messages, in words for a screen reader.
fn messages(was: &Snapshot, now: &Snapshot) -> Vec<String> {
    let all = |s: &Snapshot| -> HashMap<String, bool> {
        let said = s.chat.turns().flat_map(|t| t.said());
        said.map(|s| (s.id.clone(), s.is_read())).collect()
    };
    let (before, after) = (all(was), all(now));
    let count =
        |f: &dyn Fn(&String, bool) -> bool| after.iter().filter(|(id, r)| f(id, **r)).count();
    let came = count(&|id, read| !read && !before.contains_key(id));
    let read = count(&|id, read| read && before.get(id) != Some(&true));
    let mut out = Vec::new();
    if came > 0 {
        out.push("Your message waits to be read".to_owned());
    }
    if read > 0 && was.chat.head.id == now.chat.head.id {
        out.push("Your message was read".to_owned());
    }
    if now.state != State::Idle && now.chat.waiting.len() > was.chat.waiting.len() {
        out.push("Your message is sent after this answer".to_owned());
    }
    out
}

impl Focusable for AssistantPanel {
    /// The box, so that the cursor is there whenever the panel gets the keyboard.
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        let input = self.composer.input.as_ref();
        input.map_or_else(|| self.focus.clone(), |i| i.focus_handle(cx))
    }
}

impl BasePanel for AssistantPanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Assistant.name()
    }
}

impl Panel for AssistantPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(PanelKind::Assistant.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Assistant.title()
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

impl Render for AssistantPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.talk.is_none() {
            self.follow(cx);
        }
        if !self.asked {
            self.look_for_model(cx);
        }
        if let Some(draft) = self.restore.take() {
            self.fill(draft, window, cx);
        }
        self.take_question_focus(window, cx);
        let read_only = self.shown.as_ref().is_some_and(|s| s.read_only);
        let foot = match read_only {
            true => self.read_only_note(cx),
            false => self.composer(window, cx),
        };
        let history = self.history_view(window, cx);
        let side = self.side_view(cx);
        let (width, view) = (self.width.clone(), cx.entity_id());
        // The list of chats follows the panel's own width: when it changed, draw once more with the new one.
        let height = self.height.clone();
        let measure = canvas(
            move |bounds, window, _| {
                height.set(bounds.size.height);
                if width.replace(bounds.size.width) != bounds.size.width {
                    window.on_next_frame(move |_, cx| cx.notify(view));
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0();
        let (tall, view) = (self.view.clone(), cx.entity_id());
        let measure_messages = canvas(
            move |bounds, window, _| {
                if tall.replace(bounds.size.height) != bounds.size.height {
                    window.on_next_frame(move |_, cx| cx.notify(view));
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0();
        // A drag that ended somewhere else leaves no target.
        if self.dragged.is_some()
            && !cx.has_active_drag()
            && self.graph.read(cx).dragged_results().is_empty()
        {
            self.dragged = None;
        }
        let (target, look) = (self.target_view(), self.look_view(window, cx));
        let body = match (&self.model, self.rows.is_empty()) {
            _ if self.opening => transcript::skeleton().into_any_element(),
            (_, false) => self.messages(cx).into_any_element(),
            (Some(Err(why)), true) => slots::first_screen(self, &why.clone(), cx),
            (_, true) => self.empty(cx),
        };
        let (said, loud) = self.said.clone();
        let heard = LiveRegion::new("assistant-said", said)
            .absolute()
            .size_0()
            .overflow_hidden();
        div()
            .id("assistant")
            // Tab goes from the box to its buttons, to the buttons of the chat, and to its messages.
            .tab_group()
            .key_context(crate::actions::ctx::ASSISTANT)
            .relative()
            .size_full()
            .flex()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .on_drag_move(
                cx.listener(|this, e: &DragMoveEvent<ExternalPaths>, _, cx| {
                    let over = e.bounds.contains(&e.event.position);
                    let paths = over.then(|| e.drag(cx).paths().to_vec());
                    this.drag_over(paths.as_deref(), cx);
                }),
            )
            // Nodes dragged over from the canvas: their results can be let go here.
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                if e.pressed_button == Some(MouseButton::Left) && !cx.has_active_drag() {
                    let results = this.graph.read(cx).dragged_results();
                    this.drag_over(Some(&results), cx);
                }
            }))
            .on_hover(cx.listener(|this, over: &bool, _, cx| {
                if !over {
                    this.drag_over(None, cx);
                }
            }))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                this.dragged = None;
                this.add_pictures(paths.paths().to_vec(), cx);
                this.focus_box(window, cx);
                cx.stop_propagation();
            }))
            .on_drag_move(cx.listener(|this, e: &DragMoveEvent<Divider>, _, cx| {
                this.drag_divider(e.event.position.x, cx)
            }))
            .on_drop(cx.listener(|this, _: &Divider, _, _| this.drop_divider()))
            .child(measure)
            .children(side)
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .relative()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .debug_selector(|| "assistant-view".into())
                            .child(measure_messages)
                            .child(body),
                    )
                    .child(
                        div()
                            .flex_none()
                            .w_full()
                            .flex()
                            .justify_center()
                            .px(theme::px_space(tk::Space::M))
                            .pb(theme::px_space(tk::Space::M))
                            .child(foot.max_w(theme::px_size(tk::Size::ChatColumn))),
                    )
                    .children(history),
            )
            .children(target)
            .children(look)
            .child(if loud { heard.assertive() } else { heard })
    }
}
