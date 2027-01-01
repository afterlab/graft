//! The one thing of a page that moves: a short silent film while the pointer or the keyboard is on its card, or a sound
//! after a press on its button. It is a view of its own over the page and paints at the place its card was drawn last, so
//! a frame of it does not build the page again.

use gpui_kit::*;
use graft_tokens as tk;
use image::{Frame, RgbaImage};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::Duration,
};

use super::cover;
use crate::media::audio::{AudioLayout, AudioPlayer};
use crate::media::probe;
use crate::media::video::decoder::{DecodeRequest, Decoder, DecoderMsg};
use crate::theme;

/// A film longer than this ends here: covers are two or three seconds long.
const FRAMES: u64 = 240;

/// Where a card shows what moves, from its last draw.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub bounds: Bounds<Pixels>,
    pub corners: Corners<Pixels>,
}

/// The waveforms that are drawn with bars of one width, by their place.
type Waves = Rc<RefCell<HashMap<SharedString, cover::Peaks>>>;

/// The places of a page's cards, filled while they are drawn.
#[derive(Clone, Default)]
pub struct Places(Rc<RefCell<HashMap<SharedString, Place>>>, Waves);

impl Places {
    /// Goes into the part of a card that moves, which is relatively positioned.
    pub fn mark(&self, id: SharedString, corners: Corners<Pixels>) -> impl IntoElement + use<> {
        let all = self.0.clone();
        canvas(
            move |bounds, _, _| {
                all.borrow_mut().insert(id, Place { bounds, corners });
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0()
    }

    /// The place of the waveform of the card `id` that was drawn from `peaks` with [`cover::fitted`]: the played part is
    /// drawn from the same.
    pub fn mark_wave(&self, id: &str, peaks: cover::Peaks) -> impl IntoElement + use<> {
        let id = cover::wave_id(id);
        self.1.borrow_mut().insert(id.clone(), peaks);
        self.mark(id, Corners::default())
    }

    /// Before the cards are drawn: one that is not drawn again has no place.
    pub fn clear(&self) {
        self.0.borrow_mut().clear();
        self.1.borrow_mut().clear();
    }

    fn wave(&self, id: &SharedString) -> Option<cover::Peaks> {
        self.1.borrow().get(id).cloned()
    }

    pub fn of(&self, id: &SharedString) -> Option<Place> {
        self.0.borrow().get(id).copied()
    }
}

struct Film {
    id: SharedString,
    frames: Vec<Arc<RenderImage>>,
    at: usize,
    _task: Task<()>,
}

struct Sound {
    id: SharedString,
    path: PathBuf,
    player: Entity<AudioPlayer>,
    _follow: Subscription,
}

pub struct Stage {
    pub places: Places,
    /// What the page scrolls in: nothing is drawn outside.
    pub view: Rc<Cell<Bounds<Pixels>>>,
    film: Option<Film>,
    sound: Option<Sound>,
}

/// A sound or a film started, stopped or ended: its card shows another button.
pub struct Changed;

impl EventEmitter<Changed> for Stage {}

impl Stage {
    pub fn new(cx: &mut Context<Self>) -> Self {
        cx.on_release(|this, cx| this.end_film(cx)).detach();
        Self {
            places: Places::default(),
            view: Rc::default(),
            film: None,
            sound: None,
        }
    }

    /// The pointer or the keyboard is on the card `id`, which has this film. With reduced motion nothing moves.
    pub fn enter(&mut self, id: SharedString, path: &Path, scale: f32, cx: &mut Context<Self>) {
        if cx.reduce_motion() {
            return;
        }
        self.start(id, path, scale, tk::timing::LOOP_DELAY, cx);
    }

    /// The play button of a card with a film: it plays, also with reduced motion, and a second press ends it.
    pub fn play(&mut self, id: SharedString, path: &Path, scale: f32, cx: &mut Context<Self>) {
        if self.film.as_ref().is_some_and(|f| f.id == id) && cx.reduce_motion() {
            return self.leave(&id, cx);
        }
        self.start(id, path, scale, Duration::ZERO, cx);
    }

    fn start(
        &mut self,
        id: SharedString,
        path: &Path,
        scale: f32,
        after: Duration,
        cx: &mut Context<Self>,
    ) {
        if self.film.as_ref().is_some_and(|f| f.id == id) {
            return;
        }
        self.end_film(cx);
        let path = path.to_path_buf();
        let place = self.places.clone();
        let of = id.clone();
        let task = cx.spawn(async move |this, cx| {
            // The pointer only passes over it, most of the time.
            cx.background_executor().timer(after).await;
            let Some(place) = place.of(&of) else { return };
            let width = f32::from(place.bounds.size.width) * scale;
            let height = f32::from(place.bounds.size.height) * scale;
            let opened = cx.background_executor().spawn(async move {
                let info = probe(&path).ok()?;
                // As large as it has to be to fill its place.
                let shape = info.aspect as f32;
                let wide = width.max(height * shape).round().max(2.0);
                let size = (wide as u32, (wide / shape).round().max(2.0) as u32);
                let fps = info.fps;
                let request = DecodeRequest {
                    path,
                    start: 0,
                    fps,
                    size,
                    limit: Some(FRAMES),
                };
                Some((Decoder::spawn(request).ok()?, fps))
            });
            let Some((decoder, fps)) = opened.await else {
                return;
            };
            let step = Duration::from_secs_f64(1.0 / fps.clamp(1.0, 60.0));
            let mut whole = false;
            loop {
                let mut came = Vec::new();
                while !whole {
                    match decoder.try_next() {
                        Some(DecoderMsg::Frame(f)) => {
                            let picture = RgbaImage::from_raw(f.width, f.height, f.bgra);
                            came.extend(
                                picture.map(|p| Arc::new(RenderImage::new(vec![Frame::new(p)]))),
                            );
                        }
                        Some(DecoderMsg::End(_)) => whole = true,
                        None => break,
                    }
                }
                let on = this.update(cx, |stage, cx| {
                    let Some(film) = stage.film.as_mut().filter(|f| f.id == of) else {
                        return false;
                    };
                    let first = film.frames.is_empty();
                    film.frames.extend(came);
                    if !first {
                        film.at = next(film.at, film.frames.len(), whole);
                    }
                    cx.notify();
                    // One that cannot be read leaves the cover.
                    !(whole && film.frames.len() < 2)
                });
                if !on.unwrap_or(false) {
                    return;
                }
                cx.background_executor().timer(step).await;
            }
        });
        self.film = Some(Film {
            id,
            frames: Vec::new(),
            at: 0,
            _task: task,
        });
        cx.emit(Changed);
    }

    /// The pointer left the card.
    pub fn leave(&mut self, id: &SharedString, cx: &mut Context<Self>) {
        if self.film.as_ref().is_some_and(|f| f.id == *id) {
            self.end_film(cx);
            cx.notify();
            cx.emit(Changed);
        }
    }

    /// The card a film was started on.
    pub fn film_on(&self) -> Option<&SharedString> {
        self.film.as_ref().map(|f| &f.id)
    }

    fn end_film(&mut self, cx: &mut App) {
        for frame in self.film.take().into_iter().flat_map(|f| f.frames) {
            cx.drop_image(frame, None);
        }
    }

    /// The play button of the card `id`: plays its sound from the start, pauses it, or goes on.
    pub fn press(&mut self, id: SharedString, path: &Path, cx: &mut Context<Self>) {
        if let Some(sound) = self.sound.as_ref().filter(|s| s.id == id) {
            sound.player.update(cx, |p, cx| p.toggle(cx));
        } else {
            self.hush(cx);
            let player = cx.new(|cx| AudioPlayer::new(AudioLayout::node_body(), cx));
            let follow = cx.observe(&player, |_, _, cx| {
                cx.notify();
                cx.emit(Changed);
            });
            player.update(cx, |p, cx| {
                p.set_source(path, cx);
                p.play(cx);
            });
            self.sound = Some(Sound {
                id,
                path: path.to_path_buf(),
                player,
                _follow: follow,
            });
        }
        cx.notify();
        cx.emit(Changed);
    }

    /// Nothing sounds any more: the page is left.
    pub fn hush(&mut self, cx: &mut Context<Self>) {
        if let Some(sound) = self.sound.take() {
            sound.player.update(cx, |p, cx| p.pause(cx));
            cx.emit(Changed);
        }
        self.end_film(cx);
        cx.notify();
    }

    /// Whether the sound of `id` plays now.
    pub fn plays(&self, id: &str, cx: &App) -> bool {
        let sound = self.sound.as_ref().filter(|s| s.id == id);
        sound.is_some_and(|s| s.player.read(cx).plays())
    }

    /// The film on screen and how many of its frames are there.
    #[cfg(test)]
    pub fn film(&self) -> Option<(SharedString, usize)> {
        self.film.as_ref().map(|f| (f.id.clone(), f.frames.len()))
    }
}

/// The frame after `at`; the last one waits while more are on their way.
fn next(at: usize, count: usize, whole: bool) -> usize {
    match at + 1 < count {
        true => at + 1,
        false if whole => 0,
        false => at.min(count.saturating_sub(1)),
    }
}

impl Render for Stage {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let film = self.film.as_ref().and_then(|f| {
            let frame = f.frames.get(f.at)?.clone();
            let shape = {
                let size = frame.size(0);
                size.width.0 as f32 / size.height.0.max(1) as f32
            };
            Some((f.id.clone(), frame, shape))
        });
        let sound = self.sound.as_ref().and_then(|s| {
            let (played, ended) = s.player.update(cx, |p, _| {
                let before = p.plays();
                p.tick(window);
                let length = p.duration().max(f64::EPSILON);
                ((p.position() / length) as f32, before && !p.plays())
            });
            if ended {
                cx.emit(Changed);
            }
            let id = cover::wave_id(&s.id);
            let own = self.places.wave(&id);
            let fitted = own.is_some();
            let peaks = own.or_else(|| cover::peaks(&s.path, window, cx))?;
            Some((id, peaks, played, fitted))
        });
        let (places, view) = (self.places.clone(), self.view.clone());
        canvas(
            |_, _, _| {},
            move |_, (), window, _| {
                let mask = ContentMask { bounds: view.get() };
                window.with_content_mask(Some(mask), |window| {
                    if let Some((id, frame, shape)) = film
                        && let Some(place) = places.of(&id)
                    {
                        let whole = filling(place.bounds, shape);
                        let _ =
                            window.paint_image(place.bounds, whole, place.corners, frame, 0, false);
                    }
                    if let Some((id, peaks, played, fitted)) = sound
                        && let Some(place) = places.of(&id)
                    {
                        let ink = theme::color(tk::ColorRole::AccentHover);
                        let bars = match fitted {
                            true => cover::fitted(&peaks, place.bounds.size.width).into(),
                            false => peaks,
                        };
                        cover::paint_wave(place.bounds, &bars, 0.0..played, ink, window);
                    }
                });
            },
        )
        .absolute()
        .inset_0()
    }
}

/// A picture of this shape around `place`, as small as it can be to fill it.
fn filling(place: Bounds<Pixels>, shape: f32) -> Bounds<Pixels> {
    let wide = place.size.width.max(place.size.height * shape);
    let whole = size(wide, wide / shape);
    let left = place.origin.x - (whole.width - place.size.width) / 2.0;
    let top = place.origin.y - (whole.height - place.size.height) / 2.0;
    Bounds::new(point(left, top), whole)
}

#[cfg(test)]
mod tests {
    use super::{Stage, filling, next};
    use gpui_kit::{AppContext as _, Bounds, TestAppContext, point, px, size};
    use std::path::Path;

    /// The stage has a film from the moment the card is looked at; its pictures come after a moment.
    #[gpui_kit::test]
    fn with_reduced_motion_no_film_starts(cx: &mut TestAppContext) {
        let stage = cx.new(Stage::new);
        for (still, films) in [(true, 0), (false, 1)] {
            cx.update(|cx| cx.set_reduce_motion(still));
            stage.update(cx, |s, cx| {
                s.enter("a".into(), Path::new("a.webm"), 1.0, cx)
            });
            assert_eq!(
                stage.read_with(cx, |s, _| s.film().into_iter().count()),
                films
            );
        }
        // Its play button plays it all the same, and ends it.
        stage.update(cx, |s, cx| s.leave(&"a".into(), cx));
        cx.update(|cx| cx.set_reduce_motion(true));
        let press = |cx: &mut TestAppContext| {
            stage.update(cx, |s, cx| s.play("a".into(), Path::new("a.webm"), 1.0, cx));
            stage.read_with(cx, |s, _| s.film().is_some())
        };
        assert_eq!((press(cx), press(cx), press(cx)), (true, false, true));
        stage.update(cx, |s, cx| s.leave(&"b".into(), cx));
        assert!(
            stage.read_with(cx, |s, _| s.film().is_some()),
            "another card was left"
        );
        stage.update(cx, |s, cx| s.leave(&"a".into(), cx));
        assert!(stage.read_with(cx, |s, _| s.film().is_none()));
    }

    #[test]
    fn a_film_waits_for_its_frames_and_runs_into_its_start() {
        assert_eq!((next(0, 1, false), next(0, 2, false)), (0, 1));
        assert_eq!((next(1, 2, false), next(1, 2, true)), (1, 0));
    }

    #[test]
    fn a_film_fills_its_place_from_the_middle() {
        let place = Bounds::new(point(px(10.0), px(20.0)), size(px(200.0), px(80.0)));
        let whole = filling(place, 2.0);
        assert_eq!(whole.size, size(px(200.0), px(100.0)));
        assert_eq!(whole.origin, point(px(10.0), px(10.0)));
    }
}
