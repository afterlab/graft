//! Two video players on one transport and one clock. A plays and owns the clock (and the sound); B
//! reads A's time, so both show the same instant whatever their frame rates: B's frames are picked by
//! time, never by frame number (contract §4.5).

use std::sync::Arc;

use gpui_kit::*;

use super::viewer::CompareView;
use crate::media::{
    clock::SharedTime,
    video::{PlayerLayout, PlayerState, VideoPlayer, VideoSource},
};

/// A time apart that is a wrap of the loop, not a step.
const WRAP_JUMP_S: f64 = 0.25;

pub struct VideoPair {
    pub a: Entity<VideoPlayer>,
    pub b: Entity<VideoPlayer>,
    last_time: f64,
    _watch: [Subscription; 2],
}

impl VideoPair {
    pub fn new(
        layout: PlayerLayout,
        sources: (VideoSource, VideoSource),
        cx: &mut Context<CompareView>,
    ) -> Self {
        let shared = Arc::new(SharedTime::default());
        let a = cx.new(|cx| {
            let mut p = VideoPlayer::new(layout, cx);
            p.publish_clock(shared.clone());
            p.set_source(sources.0, cx);
            p
        });
        let b = cx.new(|cx| {
            let mut p = VideoPlayer::new(layout, cx);
            p.follow_clock(shared);
            p.set_source(sources.1, cx);
            p
        });
        // The players are not children of the view, so their frames reach it through these.
        let watch = [&a, &b].map(|p| cx.observe(p, |_, _, cx| cx.notify()));
        Self {
            a,
            b,
            last_time: 0.0,
            _watch: watch,
        }
    }

    pub fn set_layout(&self, layout: PlayerLayout, cx: &mut Context<CompareView>) {
        for p in [&self.a, &self.b] {
            p.update(cx, |p, cx| p.set_layout(layout, cx));
        }
    }

    pub fn set_visible(&self, visible: bool, cx: &mut Context<CompareView>) {
        for p in [&self.a, &self.b] {
            p.update(cx, |p, cx| p.set_visible(visible, cx));
        }
    }

    pub fn set_looping(&self, looping: bool, cx: &mut Context<CompareView>) {
        self.a.update(cx, |p, cx| p.set_looping(looping, cx));
    }

    pub fn looping(&self, cx: &App) -> bool {
        self.a.read(cx).is_looping()
    }

    pub fn playing(&self, cx: &App) -> bool {
        matches!(
            self.a.read(cx).state(),
            PlayerState::Playing | PlayerState::Queued
        )
    }

    /// The shared time (seconds) and the length of A (the transport's range).
    pub fn time(&self, cx: &App) -> (f64, f64) {
        let a = self.a.read(cx);
        (a.display_position(), a.info().map_or(0.0, |i| i.duration_s))
    }

    pub fn play(&self, cx: &mut Context<CompareView>) {
        self.a.update(cx, |p, cx| p.play(cx));
        self.b.update(cx, |p, cx| p.play(cx));
    }

    /// Stop both on the frame A shows, and show B's frame for that same time.
    pub fn pause(&self, cx: &mut Context<CompareView>) {
        self.a.update(cx, |p, cx| p.pause(cx));
        self.b.update(cx, |p, cx| p.pause(cx));
        self.align_b(cx);
    }

    pub fn toggle(&self, cx: &mut Context<CompareView>) {
        if self.playing(cx) {
            self.pause(cx);
        } else {
            self.play(cx);
        }
    }

    pub fn step(&self, delta: i64, cx: &mut Context<CompareView>) {
        self.b.update(cx, |p, cx| p.pause(cx));
        self.a.update(cx, |p, cx| p.step(delta, cx));
        self.align_b(cx);
    }

    /// Scrub both to the fraction of A's length; each shows the frame for that time.
    pub fn scrub(&self, fraction: f32, cx: &mut Context<CompareView>) {
        self.a.update(cx, |p, cx| p.scrub_to(fraction, cx));
        let t = self.a.read(cx).position();
        let total_b = self.b.read(cx).info().map_or(0.0, |i| i.duration_s);
        if total_b > 0.0 {
            self.b
                .update(cx, |p, cx| p.scrub_to((t / total_b) as f32, cx));
        }
    }

    pub fn scrub_end(&self, cx: &mut Context<CompareView>) {
        self.a.update(cx, |p, cx| p.scrub_end(cx));
        self.b.update(cx, |p, cx| p.scrub_end(cx));
    }

    /// B shows the frame for the instant A is at.
    fn align_b(&self, cx: &mut Context<CompareView>) {
        let t = self.a.read(cx).position();
        self.b.update(cx, |p, cx| p.seek(t, cx));
    }

    /// From the view's render: advance both players, then keep B with A across A's own transitions
    /// (the loop wrap restarts B, the end of a non-looping clip stops it).
    pub fn sync(&mut self, window: &mut Window, cx: &mut Context<CompareView>) {
        self.a.update(cx, |p, _| p.tick(window));
        let (t, state) = {
            let a = self.a.read(cx);
            (a.position(), a.state())
        };
        self.b.update(cx, |p, _| p.tick(window));
        let b_playing = self.b.read(cx).state() == PlayerState::Playing;
        match state {
            PlayerState::Playing if t + WRAP_JUMP_S < self.last_time => {
                self.b.update(cx, |p, cx| p.play(cx));
            }
            PlayerState::Ended if b_playing => self.pause(cx),
            _ => {}
        }
        self.last_time = t;
    }

    /// Frame numbers on screen, A then B.
    pub fn frames(&self, cx: &App) -> (Option<u64>, Option<u64>) {
        (self.a.read(cx).shown_index(), self.b.read(cx).shown_index())
    }
}
