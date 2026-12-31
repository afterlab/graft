//! The deck as it is drawn: a sign, two lines of words, the buttons that pause and stop, and the bar.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{
    self as tk, ColorRole, Motion, Radius, Size, Space, TypeRole, canvas::run_pill as pill,
};
use std::time::Instant;

use super::state::{Act, Bar, Deck, Glyph, Mark, Piece, Word};
use super::{Frame, Hint, RunWidget, glyph};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, scaled};

/// The separator between two pieces of the second line.
const DOT: &str = " · ";

fn bar_height() -> f32 {
    // High contrast gives the bar an outline, which must not eat it.
    match tk::high_contrast() {
        true => pill::BAR + 2.0 * pill::HAIRLINE,
        false => pill::BAR,
    }
}

impl Deck {
    /// The plain words of the second line, as one text.
    pub(super) fn plain_line(&self) -> String {
        let words = self.line.iter().filter_map(|p| match p {
            Piece::Plain(text) => Some(text.as_ref()),
            _ => None,
        });
        words.collect::<Vec<&str>>().join(DOT)
    }

    /// Its height with the line or the bar between it and the Run row.
    pub fn height(&self) -> f32 {
        let words = match self.line.is_empty() {
            true => pill::DECK_SHORT,
            false => pill::DECK,
        };
        words + self.bar.map_or(pill::HAIRLINE, |_| bar_height())
    }

    fn links(&self) -> usize {
        let link = |p: &&Piece| matches!(p, Piece::Link(..) | Piece::Failed(_));
        self.line.iter().filter(link).count()
    }

    pub fn buttons(&self) -> usize {
        self.words.len() + self.glyphs.len() + self.links()
    }
}

/// How far a bar without a share has swept: the left end of its piece, as a share of the track.
fn swept(still: bool) -> f32 {
    if still {
        return pill::SWEEP_REST;
    }
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let Some((period, _)) = tk::motion(Motion::Sweep, false) else {
        return pill::SWEEP_REST;
    };
    let t = START.get_or_init(Instant::now).elapsed().as_secs_f32() / period.as_secs_f32();
    ease_in_out(t.fract()) * (1.0 + pill::SWEEP_LENGTH) - pill::SWEEP_LENGTH
}

impl RunWidget {
    pub(super) fn deck_element(&self, frame: &Frame, cx: &mut Context<Self>) -> Option<AnyElement> {
        let deck = self.deck.as_ref()?;
        let still = cx.reduce_motion();
        let bar = deck.bar.map(|bar| self.bar(bar, frame, still));
        let line = match (&bar, frame.vertical) {
            (None, false) => Some(
                div()
                    .flex_none()
                    .w_full()
                    .h(scaled(pill::HAIRLINE))
                    .bg(theme::color(ColorRole::Border)),
            ),
            _ => None,
        };
        let words = self.deck_words(deck, frame.short, cx);
        let to = self.opening.to;
        // The words keep their distance to the edge that moves; the Run row covers nothing and stands still.
        let inner = div()
            .absolute()
            .left_0()
            .w_full()
            .h(scaled(to))
            .flex()
            .flex_col()
            .map(|d| match frame.up || frame.vertical {
                true => d.top_0().child(words).children(line).children(bar),
                false => d.bottom_0().children(bar).children(line).child(words),
            });
        let room = div()
            .id("run-widget-deck")
            .debug_selector(|| "run-widget-deck".to_owned())
            .flex_none()
            .relative()
            .w_full()
            .overflow_hidden()
            .child(inner);
        let Some((time, _)) = tk::motion(Motion::Pop, still) else {
            return Some(room.h(scaled(to)).into_any_element());
        };
        let from = self.opening.from;
        let opens = Animation::new(time).with_easing(ease_out_quint());
        let id = ElementId::NamedInteger("run-widget-opens".into(), self.opening.turn);
        Some(
            room.with_animation(id, opens, move |d, t| d.h(scaled(from + (to - from) * t)))
                .into_any_element(),
        )
    }

    fn bar(&self, bar: Bar, frame: &Frame, still: bool) -> Div {
        let fill = theme::color(match bar.held {
            true => ColorRole::Muted,
            false => ColorRole::AccentHover,
        });
        let (from, long) = match bar.share.part() {
            Some(part) => (0.0, part),
            // Nothing goes on yet: an empty track.
            None if bar.held => (0.0, 0.0),
            None => (swept(still), pill::SWEEP_LENGTH),
        };
        // At a free end of the card the bar follows its corners.
        let round = theme::px_radius(Radius::Medium) - scaled(pill::HAIRLINE);
        let corners = |d: Div| match frame.vertical {
            true => d.rounded_bl(round).rounded_br(round),
            false => d,
        };
        corners(div())
            .flex_none()
            .relative()
            .w_full()
            .h(scaled(bar_height()))
            .overflow_hidden()
            .bg(theme::color(ColorRole::ChromeLit))
            .when(tk::high_contrast(), |d| {
                d.border_1().border_color(theme::color(ColorRole::Border))
            })
            .child(
                div()
                    .absolute()
                    .top_0()
                    .h_full()
                    .left(relative(from))
                    .w(relative(long))
                    .when(frame.vertical, |d| {
                        d.rounded_bl(round)
                            .when(long >= 1.0, |d| d.rounded_br(round))
                    })
                    .bg(fill),
            )
    }

    fn deck_words(&self, deck: &Deck, short: bool, cx: &mut Context<Self>) -> Div {
        let mark = deck.mark.map(|mark| {
            let (sign, role) = match mark {
                Mark::Done => (Icon::Check, ColorRole::Ok),
                Mark::Warn => (Icon::Warning, ColorRole::Warn),
                Mark::Error => (Icon::ErrorCircle, ColorRole::Error),
            };
            icon(sign, Size::Icon, role)
        });
        let title = div()
            .min_w_0()
            .overflow_hidden()
            .whitespace_nowrap()
            .text_ellipsis()
            .map(|d| match deck.quiet {
                true => d
                    .type_role(TypeRole::UiSmall)
                    .text_color(theme::color(ColorRole::Muted)),
                false => d.type_role(TypeRole::Ui).font_weight(FontWeight::SEMIBOLD),
            })
            .child(match (&deck.brief, short) {
                (Some(brief), true) => brief.clone(),
                _ => deck.title.clone(),
            });
        // The short card has room for the title or the time, and with two buttons that say it all for neither.
        let time = deck.time.clone().filter(|_| !short).map(|time| {
            div()
                .id("run-widget-time")
                .debug_selector(|| "run-widget-time".to_owned())
                .flex_none()
                .whitespace_nowrap()
                .type_role(TypeRole::Value)
                .text_color(theme::color(match deck.time_left {
                    true => ColorRole::Foreground,
                    false => ColorRole::Muted,
                }))
                .child(time)
                .when(deck.time_turns, |d| {
                    d.cursor_pointer()
                        .hover(|s| s.text_color(theme::color(ColorRole::Foreground)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            if !std::mem::take(&mut this.eaten) {
                                this.so_far = !this.so_far;
                                this.changed(cx);
                            }
                        }))
                })
        });
        let first = div()
            .w_full()
            .flex()
            .items_baseline()
            .gap(theme::px_space(Space::S))
            .child(title)
            .child(div().flex_1())
            .children(time);
        let mut at = 0;
        let mut focus = || {
            at += 1;
            self.deck_focus[(at - 1).min(self.deck_focus.len() - 1)].clone()
        };
        let words: Vec<_> = (deck.words.iter())
            .map(|w| self.word_button(w, short, &focus(), cx))
            .collect();
        let glyphs: Vec<_> = (deck.glyphs.iter())
            .map(|g| self.glyph_button(*g, &focus(), cx))
            .collect();
        let links: Vec<FocusHandle> = (0..deck.links()).map(|_| focus()).collect();
        // A button stands a little off the words; the cross of a choice does not.
        let apart = !matches!(deck.glyphs.first(), None | Some(Glyph::Close(_)));
        div()
            .flex_none()
            .w_full()
            .h(scaled(match deck.line.is_empty() {
                true => pill::DECK_SHORT,
                false => pill::DECK,
            }))
            .flex()
            .items_center()
            .gap(theme::px_space(Space::S))
            .pl(theme::px_space(Space::M))
            .pr(theme::px_space(
                match deck.words.len() + deck.glyphs.len() {
                    0 => Space::M,
                    _ => Space::S,
                },
            ))
            .children(mark)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(first)
                    .when(!(deck.line.is_empty() || short && self.asking), |d| {
                        d.child(self.second_line(deck, links, cx))
                    }),
            )
            .children(words)
            .when(!glyphs.is_empty(), |d| {
                d.child(
                    div()
                        .flex_none()
                        .flex()
                        .gap(scaled(pill::GAP))
                        .when(apart, |d| d.ml(theme::px_space(Space::Xs)))
                        .children(glyphs),
                )
            })
    }

    /// `links`: the keyboard's places of what can be pressed in it.
    fn second_line(
        &self,
        deck: &Deck,
        links: Vec<FocusHandle>,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let mut line = div()
            .id("run-widget-line")
            .mt(scaled(pill::HAIRLINE))
            .w_full()
            .min_w_0()
            .overflow_hidden()
            .flex()
            .type_role(TypeRole::UiSmall)
            .text_color(theme::color(ColorRole::Muted));
        if !(deck.words.is_empty() || deck.plain_line().is_empty()) {
            line = line
                .debug_selector(|| "run-widget-line".to_owned())
                .on_hover(
                    cx.listener(|this, over: &bool, _, cx| this.hover(Hint::Line, *over, cx)),
                );
        }
        if let Some(act) = deck.line_act {
            line = line
                .cursor_pointer()
                .hover(|s| s.text_color(theme::color(ColorRole::Foreground)))
                .on_click(cx.listener(move |this, _, window, cx| this.act(act, window, cx)));
        }
        let mut links = links.into_iter();
        let mut link = |id: &'static str, name: &SharedString| {
            div()
                .id(id)
                .debug_selector(move || id.to_owned())
                .aria_label(name.clone())
                .when_some(links.next(), |d, focus| d.track_focus(&focus))
                .focus_visible(|s| s.bg(theme::color(ColorRole::Field)))
                .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
                .flex_none()
                .cursor_pointer()
        };
        // The plain words are one text, so that they end in one ellipsis.
        let mut plain = String::new();
        for (i, piece) in deck.line.iter().enumerate() {
            let dot = if i > 0 { DOT } else { "" };
            match piece {
                Piece::Plain(text) => {
                    plain.push_str(dot);
                    plain.push_str(text);
                }
                Piece::Bright(text) => {
                    line = line.child(
                        div()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_ellipsis()
                            .text_color(theme::color(ColorRole::Foreground))
                            .child(text.clone()),
                    );
                }
                Piece::Failed(text) => {
                    line = line.child(
                        link("run-widget-failed", text)
                            .text_color(theme::color(ColorRole::Error))
                            .hover(|s| s.underline())
                            .child(text.clone())
                            .on_click(cx.listener(|this, _, window, cx| {
                                if !std::mem::take(&mut this.eaten) {
                                    this.act(Act::ShowFailed, window, cx)
                                }
                            })),
                    );
                }
                Piece::Link(act, text) => {
                    let act = *act;
                    line = line
                        .child(div().flex_none().whitespace_nowrap().child(dot))
                        .child(
                            link("run-widget-undo", text)
                                .underline()
                                .text_color(theme::color(ColorRole::Foreground))
                                .child(text.clone())
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    if std::mem::take(&mut this.eaten) {
                                        return;
                                    }
                                    if this.asking {
                                        this.stop_asking(window, cx);
                                    }
                                    this.act(act, window, cx)
                                })),
                        );
                }
            }
        }
        line.when(!plain.is_empty(), |d| {
            d.child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_ellipsis()
                    .child(plain),
            )
        })
    }

    fn word_button(
        &self,
        word: &Word,
        short: bool,
        focus: &FocusHandle,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let act = word.act;
        let id = match act {
            Act::StopThis => "run-widget-stop-this",
            Act::StopAll => "run-widget-stop-all",
            Act::StopAfterThis => "run-widget-stop-after",
            Act::Resume => "run-widget-resume",
            Act::RunFailedAgain => "run-widget-again",
            Act::VarySeed => "run-widget-vary",
            Act::SetUp => "run-widget-setup",
            Act::KeepHeld => "run-widget-keep",
            _ => "run-widget-show",
        };
        self.button(id, word.label.clone(), focus)
            .h(theme::px_size(Size::Control))
            .px(scaled(pill::WORD_PAD - pill::HAIRLINE))
            .gap(scaled(pill::WORD_GAP))
            .bg(theme::hsla(tk::menu_highlight(false)))
            .hover(|s| s.bg(theme::hsla(tk::hover_of(tk::menu_highlight(false)))))
            .active(|s| s.bg(theme::color(ColorRole::Field)))
            // The answer Enter gives is marked, however the question was opened.
            .focus(|s| s.border_color(theme::color(ColorRole::Accent)))
            .whitespace_nowrap()
            .font_weight(FontWeight::SEMIBOLD)
            .when(word.play, |d| {
                d.child(glyph(
                    Icon::PlayFilled,
                    pill::GLYPH_SMALL,
                    theme::color(ColorRole::Foreground),
                ))
            })
            .child(match (&word.brief, short) {
                (Some(brief), true) => brief.clone(),
                _ => word.label.clone(),
            })
            .on_click(cx.listener(move |this, _, window, cx| {
                if std::mem::take(&mut this.eaten) {
                    return;
                }
                if this.asking {
                    this.stop_asking(window, cx);
                }
                this.act(act, window, cx);
            }))
    }

    fn glyph_button(
        &self,
        which: Glyph,
        focus: &FocusHandle,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let (id, name, sign) = match which {
            Glyph::Pause => (
                "run-widget-pause",
                "Pause after this run",
                Icon::PauseFilled,
            ),
            Glyph::Stop => ("run-widget-stop", "Stop", Icon::StopFilled),
            Glyph::Close(None) => ("run-widget-close", "Go on", Icon::Close),
            Glyph::Close(Some(Act::LetGo)) => {
                ("run-widget-close", "Let these runs go", Icon::Close)
            }
            Glyph::Close(Some(_)) => ("run-widget-close", "Close", Icon::Close),
        };
        self.quiet_button(id, name, focus, Hint::Deck(name), cx)
            .size(scaled(pill::GLYPH_BUTTON))
            .child(glyph(
                sign,
                pill::GLYPH,
                theme::color(ColorRole::Foreground),
            ))
            .on_click(cx.listener(move |this, _, window, cx| {
                if std::mem::take(&mut this.eaten) {
                    return;
                }
                match which {
                    Glyph::Pause => this.act(Act::Pause, window, cx),
                    Glyph::Stop => {
                        this.press_stop(window, cx);
                    }
                    Glyph::Close(None) => this.stop_asking(window, cx),
                    Glyph::Close(Some(act)) => this.act(act, window, cx),
                }
            }))
    }
}
