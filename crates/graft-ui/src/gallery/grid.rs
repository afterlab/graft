//! Rows of cards in one scrolled list, with headings between them. Only the rows in view are built. The grid is one stop
//! of the Tab key: the arrow keys go from card to card, and what a card has inside is reached by Tab from the card the
//! keyboard is on.

use gpui_kit::*;
use graft_tokens as tk;
use std::collections::HashMap;

use crate::theme;

/// One line of the list. `H` is what the page puts between the cards: a heading, a note.
#[derive(Clone, Debug, PartialEq)]
pub enum Row<H> {
    Other(H),
    /// Cards beside each other, by id.
    Cards(Vec<SharedString>),
}

/// How many cards stand beside each other in `width`, and how wide each is.
pub fn columns(width: Pixels, min: Pixels, gap: Pixels) -> (usize, Pixels) {
    let count = ((width + gap) / (min + gap)).floor().max(1.0);
    (count as usize, (width - gap * (count - 1.0)) / count)
}

/// `cards` in rows of `count`.
pub fn rows<H>(cards: impl IntoIterator<Item = SharedString>, count: usize) -> Vec<Row<H>> {
    let cards: Vec<SharedString> = cards.into_iter().collect();
    (cards.chunks(count.max(1)))
        .map(|row| Row::Cards(row.to_vec()))
        .collect()
}

pub struct Grid<H> {
    pub list: ListState,
    rows: Vec<Row<H>>,
    /// The scale the rows were measured at.
    scale: f32,
    /// About what a row takes, for those not drawn yet; the width it was given out at, and whether it still has to be.
    height: Pixels,
    wide: Pixels,
    due: bool,
    /// The card Tab comes to.
    cursor: Option<SharedString>,
    handles: HashMap<SharedString, FocusHandle>,
}

impl<H: Clone + PartialEq> Default for Grid<H> {
    fn default() -> Self {
        let overdraw = theme::scaled(tk::library::OVERDRAW);
        Self {
            list: ListState::new(0, ListAlignment::Top, overdraw),
            rows: Vec::new(),
            scale: theme::ui_scale(),
            height: Pixels::ZERO,
            wide: Pixels::ZERO,
            due: false,
            cursor: None,
            handles: HashMap::new(),
        }
    }
}

impl<H: Clone + PartialEq> Grid<H> {
    /// Takes the rows as they are now. A list that only changed keeps its place; `anew`: another page starts at its top.
    /// `height`: about what a row of cards takes, so that the scrollbar is right before the rows were drawn.
    pub fn set(&mut self, rows: Vec<Row<H>>, anew: bool, height: Pixels) {
        self.height = height;
        if self.scale != theme::ui_scale() {
            self.scale = theme::ui_scale();
            self.list.remeasure();
        }
        if anew {
            self.list.reset_with_uniform_height(rows.len(), height);
            self.cursor = None;
        } else if rows != self.rows {
            let (old, new) = (self.rows.len(), rows.len());
            let head = (self.rows.iter().zip(&rows))
                .take_while(|(a, b)| a == b)
                .count();
            let tail = (self.rows.iter().rev().zip(rows.iter().rev()))
                .take_while(|(a, b)| a == b)
                .count()
                .min(old.min(new) - head);
            let anew = new - head - tail;
            if anew > 1 {
                // Rows that were never drawn have no height in a spliced list: End and the scrollbar would miss them.
                let top = self.list.logical_scroll_top();
                self.list.reset_with_uniform_height(new, height);
                self.list.scroll_to(ListOffset {
                    item_ix: top.item_ix.min(new.saturating_sub(1)),
                    ..top
                });
            } else {
                self.list.splice(head..old - tail, anew);
            }
        }
        self.rows = rows;
        let there = self
            .cursor
            .as_ref()
            .is_some_and(|id| self.place(id).is_some());
        if !there {
            let first = self.cards().next().cloned();
            self.cursor = first;
        }
    }

    /// To call in each render, after `set`. A list forgets how high its rows are when it is laid out at another width,
    /// the first time too: the scrollbar and End would then know only the rows in view. They get their height back in the
    /// frame after it.
    pub fn even<V: 'static>(&mut self, width: Pixels, window: &mut Window, cx: &mut Context<V>) {
        if self.wide != width {
            (self.wide, self.due) = (width, true);
            cx.on_next_frame(window, |_, _, cx| cx.notify());
        } else if self.due {
            self.due = false;
            let _ = self.list.clone().with_uniform_item_height(self.height);
        }
    }

    pub fn row(&self, ix: usize) -> Option<&Row<H>> {
        self.rows.get(ix)
    }

    fn cards(&self) -> impl Iterator<Item = &SharedString> {
        self.rows.iter().flat_map(|row| match row {
            Row::Cards(cards) => cards.as_slice(),
            Row::Other(_) => &[],
        })
    }

    /// The row and the column of a card.
    fn place(&self, id: &SharedString) -> Option<(usize, usize)> {
        self.rows.iter().enumerate().find_map(|(row, cards)| {
            let Row::Cards(cards) = cards else {
                return None;
            };
            Some((row, cards.iter().position(|c| c == id)?))
        })
    }

    /// The focus of a card: for its `track_focus`.
    pub fn handle(&mut self, id: &SharedString, cx: &mut App) -> FocusHandle {
        let new = || cx.focus_handle();
        let handle = self.handles.entry(id.clone()).or_insert_with(new);
        handle.clone().tab_stop(self.cursor.as_ref() == Some(id))
    }

    pub fn is_cursor(&self, id: &SharedString) -> bool {
        self.cursor.as_ref() == Some(id)
    }

    pub fn cursor(&self) -> Option<&SharedString> {
        self.cursor.as_ref()
    }

    /// How many rows are in view, one less so that one stays.
    fn page(&self) -> usize {
        let high = self.list.viewport_bounds().size.height;
        let one = self
            .list
            .bounds_for_item(self.list.logical_scroll_top().item_ix);
        let one = one.map_or(Pixels::ZERO, |b| b.size.height);
        match one > Pixels::ZERO {
            true => ((high / one).floor() as usize).saturating_sub(1).max(1),
            false => 1,
        }
    }

    /// The card a key leads to from the one the keyboard is on; none for another key and at the edge.
    pub fn step(&self, key: &str) -> Option<SharedString> {
        let at = self.cursor.as_ref()?;
        let (row, column) = self.place(at)?;
        let all: Vec<&SharedString> = self.cards().collect();
        let here = all.iter().position(|id| *id == at)?;
        // The next row that has cards, headings between them passed over.
        let beside = |row: &Row<H>| match row {
            Row::Cards(cards) => cards.get(column).or(cards.last()).cloned(),
            Row::Other(_) => None,
        };
        match key {
            "left" => all.get(here.checked_sub(1)?).map(|id| (*id).clone()),
            "right" => all.get(here + 1).map(|id| (*id).clone()),
            "up" => self.rows[..row].iter().rev().find_map(beside),
            "down" => self.rows[row + 1..].iter().find_map(beside),
            "home" => all.first().map(|id| (*id).clone()),
            "end" => all.last().map(|id| (*id).clone()),
            "pageup" | "pagedown" => {
                let down = key == "pagedown";
                let page = self.page();
                let to = match down {
                    true => (row + page).min(self.rows.len() - 1),
                    false => row.saturating_sub(page),
                };
                // The row it lands on may be a heading; past the last cards the edge counts.
                match down {
                    true => (self.rows[row + 1..=to].iter().rev())
                        .find_map(beside)
                        .or_else(|| self.rows[to..].iter().find_map(beside)),
                    false => (self.rows[to..row].iter())
                        .find_map(beside)
                        .or_else(|| self.rows[..to].iter().rev().find_map(beside)),
                }
            }
            _ => None,
        }
        .filter(|id| id != at)
    }

    /// Puts the keyboard on a card and brings it into view, the heading above the first row too.
    pub fn go(&mut self, id: SharedString, window: &mut Window, cx: &mut App) {
        let Some((row, _)) = self.place(&id) else {
            return;
        };
        self.cursor = Some(id.clone());
        let first = !(self.rows[..row].iter()).any(|r| matches!(r, Row::Cards(_)));
        match first {
            true => self.list.scroll_to(ListOffset::default()),
            false => self.list.scroll_to_reveal_item(row),
        }
        let handle = self.handle(&id, cx);
        window.focus(&handle, cx);
    }

    /// The pointer pressed a card: Tab comes back to it.
    pub fn touch(&mut self, id: &SharedString) {
        self.cursor = Some(id.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid, Row, columns, rows};
    use gpui_kit::{SharedString, px};

    fn grid() -> Grid<&'static str> {
        let ids = |s: &'static str| s.split(' ').map(SharedString::from).collect::<Vec<_>>();
        let mut all = vec![Row::Other("Pictures")];
        all.extend(rows(ids("a b c d e"), 3));
        all.push(Row::Other("Video"));
        all.extend(rows(ids("f g h"), 3));
        let mut grid = Grid::default();
        grid.set(all, true, px(300.0));
        grid
    }

    #[test]
    fn as_many_cards_as_fit_share_the_width() {
        let at = |w: f32| {
            let (count, width) = columns(px(w), px(260.0), px(16.0));
            (count, f32::from(width))
        };
        assert_eq!(at(1336.0), (4, 322.0));
        assert_eq!(at(836.0), (3, 268.0));
        assert_eq!(at(200.0), (1, 200.0));
    }

    #[test]
    fn the_arrows_go_from_card_to_card_over_the_headings() {
        let mut grid = grid();
        let mut go = |from: &'static str, key: &str| {
            grid.touch(&from.into());
            grid.step(key).map(|id| id.to_string())
        };
        let some = |id: &str| Some(id.to_owned());
        assert_eq!(go("a", "right"), some("b"));
        assert_eq!(go("c", "right"), some("d"));
        assert_eq!(go("c", "down"), some("e"), "the last of a shorter row");
        assert_eq!(go("d", "down"), some("f"));
        assert_eq!(go("h", "up"), some("e"));
        assert_eq!(
            (go("a", "left"), go("a", "up"), go("h", "down")),
            (None, None, None)
        );
        assert_eq!((go("e", "home"), go("a", "end")), (some("a"), some("h")));
        assert_eq!(
            (go("a", "pagedown"), go("h", "pageup")),
            (some("d"), some("e"))
        );
        assert_eq!((go("h", "pagedown"), go("b", "pageup")), (None, None));
        assert_eq!(go("a", "x"), None);
    }

    #[test]
    fn a_card_that_is_gone_gives_its_place_to_the_first() {
        let mut grid = grid();
        assert!(grid.is_cursor(&"a".into()));
        grid.touch(&"g".into());
        grid.set(
            vec![Row::Cards(vec!["x".into(), "g".into()])],
            false,
            px(300.0),
        );
        assert!(grid.is_cursor(&"g".into()));
        grid.touch(&"g".into());
        grid.set(
            vec![Row::Cards(vec!["x".into(), "g".into()])],
            true,
            px(300.0),
        );
        assert_eq!(
            grid.cursor().map(|c| &**c),
            Some("x"),
            "another page starts at its first card"
        );
        grid.set(vec![Row::Cards(vec!["x".into()])], false, px(300.0));
        assert!(grid.is_cursor(&"x".into()));
        assert_eq!(grid.list.item_count(), 1);
    }
}
