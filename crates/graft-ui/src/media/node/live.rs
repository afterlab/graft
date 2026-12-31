//! What a node streams while it runs (`ctx.stream`): the newest picture, the text so far and the sound so far, under each other.

use std::sync::Arc;

use gpui_kit::*;
use graft_tokens as tk;

use super::HostSize;
use crate::canvas::viewport::Lod;
use crate::media::{audio::AudioPlayer, still};
use crate::theme;

/// Lines of the text kept for the view: the last ones.
const LINES: usize = 200;

/// The parts a node has streamed by now.
#[derive(Clone, Default)]
pub struct LiveParts<'a> {
    /// The newest picture and its size.
    pub picture: Option<(Arc<RenderImage>, u32, u32)>,
    /// How many pictures there were.
    pub pictures: u32,
    pub text: &'a str,
    /// Rate, channels and the interleaved samples so far.
    pub sound: Option<(u32, u16, &'a [f32])>,
    /// The player that has that sound already.
    pub take: Option<&'a Entity<AudioPlayer>>,
}

#[derive(Default)]
pub(super) struct Live {
    picture: Option<(Arc<RenderImage>, u32, u32)>,
    pictures: u32,
    lines: Vec<String>,
    /// Follows the end of the text unless the user scrolled up.
    scroll: ScrollHandle,
    pub player: Option<Entity<AudioPlayer>>,
}

fn gap() -> f32 {
    tk::space(tk::Space::Xs)
}

impl Live {
    /// Takes the picture and the text of `parts` (the host feeds the player).
    pub fn set(&mut self, parts: &LiveParts) {
        (self.picture, self.pictures) = (parts.picture.clone(), parts.pictures);
        let mut lines: Vec<String> = parts.text.lines().rev().take(LINES).map(str::to_owned).collect();
        lines.reverse();
        if lines != self.lines {
            let end = f32::from(self.scroll.max_offset().y + self.scroll.offset().y);
            if end <= tk::font(tk::TypeRole::Value).line_height {
                self.scroll.scroll_to_bottom();
            }
            self.lines = lines;
        }
    }

    fn picture_height(&self, size: HostSize, width: f32) -> Option<f32> {
        let (_, w, h) = self.picture.as_ref()?;
        Some((width * *h as f32 / (*w).max(1) as f32).min(size.still().max_height))
    }

    pub fn height(&self, size: HostSize, width: f32, cx: &App) -> f32 {
        let picture = self.picture_height(size, width);
        let caption = picture.filter(|_| self.pictures > 1).map(|_| still::caption_height());
        let text = (!self.lines.is_empty()).then(|| still::writing_height(&self.lines, &size.still(), width));
        let sound = self.player.as_ref().map(|p| p.read(cx).preferred_height());
        let parts: Vec<f32> = [picture, caption, text, sound].into_iter().flatten().collect();
        parts.iter().sum::<f32>() + gap() * parts.len().saturating_sub(1) as f32
    }

    pub fn element(&self, size: HostSize, width: f32, lod: Lod, cx: &App) -> AnyElement {
        let mut column = div().w(theme::rem_of(width)).flex().flex_col().gap(theme::rem_of(gap()));
        if let (Some(height), Some((image, ..))) = (self.picture_height(size, width), &self.picture) {
            let mut stage = still::sunken(height);
            if lod != Lod::Silhouette {
                stage = stage.child(img(image.clone()).size_full().object_fit(ObjectFit::Contain));
            }
            column = column.child(stage);
            if self.pictures > 1 {
                column = column.child(still::caption_line(format!("Picture {}", self.pictures)));
            }
        }
        if !self.lines.is_empty() {
            let height = still::writing_height(&self.lines, &size.still(), width);
            column = column.child(if lod == Lod::Full { still::writing(&self.lines, height, &self.scroll) } else { still::sunken(height) });
        }
        if let Some(player) = &self.player {
            column = column.child(if lod == Lod::Full { player.clone().into_any_element() } else { still::sunken(player.read(cx).preferred_height()).into_any_element() });
        }
        column.into_any_element()
    }
}
